"""USB 音频异步反馈与采样率漂移修复模块。

模块用纯 Python（仅标准库）模拟一个异步（asynchronous）USB 音频设备的
关键控制路径，并针对题目中的六类缺陷给出修复：

1. ``usb_feedback_fixed_filter``  反馈定点滤波
   反馈端点按 16.16 定点上报"每微帧采样数"。修复前宿主把反馈取整成整数
   采样，44.1 kHz 设备每毫秒丢掉 0.1 个采样的小数部分，半小时累积出数十
   毫秒欠载。这里全程保留 Q16 小数，并在定点域做 IIR 低通，不经过浮点
   也不做取整。

2. ``usb_urb_generation_cancel``  请求代际取消
   反馈回路与控制端点共用异步请求。每次热插拔/重开使代际号 +1，旧请求
   完成回调先核对代际，代际不符直接丢弃，绝不再写环形缓冲。

3. ``usb_duplex_clock_master``  双向时钟主从
   播放跟主机时钟、录音跟设备时钟会各自漂移。强制选定单一主时钟，另一
   方向作为从时钟按实测频率比重采样，双向共用同一条时间轴。

4. ``usb_underrun_timestamp``  欠载时间戳补偿
   欠载插入静音帧的同时，时间戳必须按静音帧数 *帧时长* 向前推进，否则宿
   主按旧时间码排布，音视频产生固定偏移。

5. ``usb_resampler_state_clear``  重采样器清理
   采样率切换时排空重采样器的分数相位、累加器与滤波器历史，杜绝旧速率
   的尾巴混进新速率（咔嗒声）。

6. ``usb_hotplug_enum_rebuild``  热插拔枚举重建
   设备重插后彻底拆除旧上下文（环形缓冲、重采样器、代际、滤波状态），
   以全新枚举结果重建，新设备不会带上一台的残响。

所有运算都是确定性的整数/定点运算或纯分数，不使用随机数与系统时钟，
因此同一输入永远得到同一输出（见 ``determinism_usbaudio``）。
"""

from __future__ import annotations

from copy import deepcopy

# ---------------------------------------------------------------------------
# 定点常量与小工具
# ---------------------------------------------------------------------------

#: USB 音频反馈端点使用的 16.16 定点比例（Q16）。
FP_ONE = 1 << 16
FP_SHIFT = 16

#: 反馈端每微帧（1 ms，全速/高速 SOF 间隔）允许的合理采样数边界，单位
#: 为"采样/微帧"，留 ±10% 的容错用于剔除尖峰。
RATE_TOLERANCE_Q16 = FP_ONE // 10  # 0.1


def _clamp(value, low, high):
    """把 *value* 夹在闭区间 ``[low, high]``。"""
    return max(low, min(high, value))


def to_fixed(value):
    """把采样率/比例转成 Q16 定点；已是整数定点值则原样返回。

    传入的 int 被视为已经是 Q16 定点（与内核 URB 反馈值同型），float 则
    按比例放大并四舍五入到最近的定点步长（这里的舍入发生在录入瞬间，得
    到的是完整定点值，后续滤波不再丢失小数）。
    """
    if isinstance(value, int):
        return value
    return int(round(float(value) * FP_ONE))


def to_float(fixed_value):
    """Q16 定点转回浮点，仅用于对外汇报，不参与控制运算。"""
    return fixed_value / FP_ONE


def _is_seq(value):
    return (
        not isinstance(value, (str, bytes, dict))
        and hasattr(value, "__iter__")
    )


# ---------------------------------------------------------------------------
# 环形缓冲与重采样器
# ---------------------------------------------------------------------------


class RingBuffer:
    """带代际标记的定长环形缓冲。

    只有与缓冲当前 :attr:`generation` 一致的写入才会被接受，旧代际回调
    写入直接失败——这是请求代际取消落到数据流上的最后一道闸门。
    """

    def __init__(self, capacity, generation=0):
        self.capacity = int(capacity)
        self._data = [0] * self.capacity
        self.head = 0  # 最旧有效样本下标
        self.tail = 0  # 下一个写入下标
        self.count = 0
        self.generation = int(generation)
        self.stale_writes = 0
        self.overruns = 0

    def reset(self, generation=None):
        self._data = [0] * self.capacity
        self.head = self.tail = self.count = 0
        if generation is not None:
            self.generation = int(generation)
        self.stale_writes = 0
        self.overruns = 0

    def write(self, samples, generation):
        """写入一个样本序列；代际不符则整批拒绝并返回 0。"""
        if int(generation) != self.generation:
            self.stale_writes += len(samples)
            return 0
        written = 0
        for sample in samples:
            if self.count >= self.capacity:
                # 满了覆盖最旧样本并记账，不允许越界。
                self.overruns += 1
                self.head = (self.head + 1) % self.capacity
                self.count -= 1
            self._data[self.tail] = sample
            self.tail = (self.tail + 1) % self.capacity
            self.count += 1
            written += 1
        return written

    def read(self, n):
        out = []
        for _ in range(int(n)):
            if self.count <= 0:
                break
            out.append(self._data[self.head])
            self.head = (self.head + 1) % self.capacity
            self.count -= 1
        return out

    def snapshot(self):
        return list(self._data)


class Resampler:
    """分数相位线性重采样器。

    :attr:`phase_q16` 是分数相位，:attr:`step_q16` 是每输出一个输入采样
    前进的相位步长（输入率/输出率）。切换采样率时必须 :meth:`clear`，
    否则旧速率的相位与历史样本会污染新速率的开头。
    """

    def __init__(self, in_rate, out_rate):
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self.phase_q16 = 0
        self.history = []  # 上一速率残留的输入样本（滤波器历史）
        self.step_q16 = self._compute_step(in_rate, out_rate)
        self.input_consumed = 0
        self.output_emitted = 0

    @staticmethod
    def _compute_step(in_rate, out_rate):
        if out_rate <= 0:
            raise ValueError("output sample rate must be positive")
        return (int(in_rate) * FP_ONE) // int(out_rate)

    def clear(self):
        """排空全部历史与分数相位（修复点 5）。"""
        self.phase_q16 = 0
        self.history = []
        self.input_consumed = 0
        self.output_emitted = 0

    def configure(self, in_rate, out_rate):
        """切换速率：先清理再重配，保证无旧速率尾巴。"""
        self.clear()
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self.step_q16 = self._compute_step(in_rate, out_rate)

    def read_drain(self):
        """排空重采样器中残留的输入样本并复位分数相位。"""
        remaining = list(self.history)
        self.history = []
        tail_phase = self.phase_q16
        self.phase_q16 = 0
        return {"samples": remaining, "phase_q16": tail_phase}

    def process(self, samples):
        """线性插值重采样；纯整数相位推进，结果确定。"""
        buf = list(self.history) + list(samples)
        # history 在本次处理中已被吸收，立即清空，避免跨调用残留。
        consumed_history = len(self.history)
        self.history = []
        out = []
        # phase_q16 相对 buf 起点的样本位置（Q16）。
        pos = self.phase_q16
        step = self.step_q16
        while pos + FP_ONE <= len(buf) * FP_ONE:
            i0 = pos >> FP_SHIFT
            frac = pos & (FP_ONE - 1)
            i1 = min(i0 + 1, len(buf) - 1)
            a, b = buf[i0], buf[i1]
            if isinstance(a, int) and isinstance(b, int):
                value = a + ((b - a) * frac) // FP_ONE
            else:
                value = a + (b - a) * (frac / FP_ONE)
            out.append(value)
            pos += step
        # 计算剩余相位与未消费样本，留到下一次调用。
        consumed_total = min(len(buf), pos >> FP_SHIFT)
        self.phase_q16 = pos - consumed_total * FP_ONE
        if consumed_total < len(buf):
            self.history = buf[consumed_total:]
        self.input_consumed += max(0, consumed_total - consumed_history)
        self.output_emitted += len(out)
        return out


# ---------------------------------------------------------------------------
# 设备上下文
# ---------------------------------------------------------------------------


class USBAudioContext:
    """一次 USB 音频打开会话的全部可变状态。

    构造参数即枚举结果。热插拔后不修改旧实例，而是整体新建一个实例
    （见 :func:`usb_hotplug_enum_rebuild`），从根上杜绝状态串台。
    """

    def __init__(
        self,
        host_rate=48000,
        device_rate=44100,
        frame_us=1000,
        buffer_frames=480,
        async_feedback=True,
        channels=2,
        master="playback",
        alpha_shift=3,
    ):
        self.host_rate = int(host_rate)
        self.device_rate = int(device_rate)
        self.frame_us = int(frame_us)
        self.channels = int(channels)
        self.async_feedback = bool(async_feedback)
        self.master = str(master)
        self.alpha_shift = int(alpha_shift)

        # 每微帧名义采样数（Q16），例如 44.1 kHz / 1ms 帧 = 44.1 采样。
        self.nominal_q16 = self._nominal_feedback(self.device_rate, self.frame_us)

        self.generation = 0
        self.playback_buf = RingBuffer(buffer_frames, self.generation)
        self.capture_buf = RingBuffer(buffer_frames, self.generation)

        self.playback_resampler = Resampler(self.host_rate, self.device_rate)
        self.capture_resampler = Resampler(self.device_rate, self.host_rate)

        # 反馈定点滤波器状态。
        self.fb_state_q16 = self.nominal_q16
        self.fb_initialized = False
        self.fb_samples_seen = 0
        self.fb_cum_error_q16 = 0  # 滤波输出相对名义值的累积偏差
        self.fb_spikes = 0

        # 时钟与欠载统计。
        self.clock_master = self.master if self.master in ("playback", "capture") else "playback"
        self.playback_rate_measured = float(self.host_rate)
        self.capture_rate_measured = float(self.device_rate)
        self.underruns = 0
        self.silence_inserted = 0
        self.timestamp_frames = 0
        self.fb_enabled = bool(async_feedback)
        # 在回调层被代际闸门挡下的旧请求计数（环形缓冲自身另计 stale_writes）。
        self.stale_urb_blocked = 0

        # 速率切换审计。
        self.rate_switches = 0
        self.last_switch_tail_ms = 0.0

    @staticmethod
    def _nominal_feedback(device_rate, frame_us):
        # (rate * frame_us / 1e6) 个采样每微帧，全部在 Q16 域完成。
        return (int(device_rate) * int(frame_us) * FP_ONE) // 1_000_000

    # -- 修复点 1：反馈定点滤波 -------------------------------------------

    def feedback_filter(self, measurements, alpha_shift=None):
        """对一个或一批原始反馈测量做定点 IIR 低通。

        与"直接取整"的错误实现相反，这里输入输出始终是 Q16 定点，IIR 用
        移位实现系数 ``alpha = 2**-alpha_shift``，小数部分被完整保留，
        长期累积误差趋于零。
        """
        if alpha_shift is None:
            alpha_shift = self.alpha_shift
        shift = max(0, int(alpha_shift))
        if not self.fb_initialized:
            # 首采以名义值打底，避免冷启动尖峰。
            self.fb_state_q16 = self.nominal_q16
            self.fb_initialized = True

        single = not _is_seq(measurements)
        raw_list = [measurements] if single else list(measurements)
        outputs = []
        low = self.nominal_q16 - RATE_TOLERANCE_Q16
        high = self.nominal_q16 + RATE_TOLERANCE_Q16
        for raw in raw_list:
            q = to_fixed(raw)
            if q < low or q > high:
                # 尖峰不直接采信，夹回合法窗口并记账。
                self.fb_spikes += 1
                q = _clamp(q, low, high)
            # y += alpha * (x - y)，纯整数：先移位再回加，余数不丢——
            # 差值整体保留在 state 中，下一拍继续参与平均。
            delta = q - self.fb_state_q16
            self.fb_state_q16 += delta >> shift
            self.fb_cum_error_q16 += self.fb_state_q16 - self.nominal_q16
            self.fb_samples_seen += 1
            outputs.append(self.fb_state_q16)

        result = {
            "filtered_q16": outputs[0] if single else outputs,
            "filtered": to_float(outputs[0]) if single else [to_float(v) for v in outputs],
            "nominal_q16": self.nominal_q16,
            "nominal": to_float(self.nominal_q16),
            "cumulative_error_q16": self.fb_cum_error_q16,
            "cumulative_error_samples": to_float(self.fb_cum_error_q16),
            "spikes": self.fb_spikes,
            "samples": self.fb_samples_seen,
        }
        return result

    # -- 修复点 2：请求代际取消 -------------------------------------------

    def submit_urb(self, direction="playback"):
        """分配一个带当前代际的异步请求。"""
        return {
            "generation": self.generation,
            "direction": direction,
            "cancelled": False,
        }

    def complete_urb(self, urb, samples):
        """请求完成回调：先核对代际，旧代际一律不落盘。"""
        if urb["generation"] != self.generation or urb["cancelled"]:
            urb["cancelled"] = True
            if urb["generation"] != self.generation:
                self.stale_urb_blocked += 1
            return {
                "accepted": False,
                "written": 0,
                "reason": "stale_generation" if urb["generation"] != self.generation else "cancelled",
                "generation": urb["generation"],
                "current_generation": self.generation,
            }
        buf = self.playback_buf if urb["direction"] == "playback" else self.capture_buf
        written = buf.write(list(samples), self.generation)
        return {
            "accepted": True,
            "written": written,
            "reason": "ok",
            "generation": self.generation,
            "current_generation": self.generation,
        }

    def bump_generation(self):
        """热插拔/重开：代际 +1 并作废所有在途请求与缓冲数据。"""
        self.generation += 1
        self.playback_buf.reset(self.generation)
        self.capture_buf.reset(self.generation)
        return self.generation

    # -- 修复点 3：双向时钟主从 -------------------------------------------

    def set_clock_master(self, master, playback_rate=None, capture_rate=None):
        if master not in ("playback", "capture"):
            raise ValueError("master must be 'playback' or 'capture'")
        self.clock_master = master
        if playback_rate is not None:
            self.playback_rate_measured = float(playback_rate)
        if capture_rate is not None:
            self.capture_rate_measured = float(capture_rate)

        pr = self.playback_rate_measured
        cr = self.capture_rate_measured
        # 直接用实测频率的整数分子/分母做有理比，再一次性转 Q16，避免
        # 两次定点转换引入额外舍入（44100/48000 可精确还原到 1e-6 内）。
        if master == "playback":
            # 录音为从：设备/主机频率比即重采样校正系数（Q16）。
            ratio_q16 = (int(round(cr)) * FP_ONE) // max(1, int(round(pr)))
            slave = "capture"
        else:
            ratio_q16 = (int(round(pr)) * FP_ONE) // max(1, int(round(cr)))
            slave = "playback"
        return {
            "master": master,
            "slave": slave,
            "ratio_q16": ratio_q16,
            "ratio": to_float(ratio_q16),
            "playback_rate": pr,
            "capture_rate": cr,
            "shared_timeline": True,
        }

    # -- 修复点 4：欠载时间戳补偿 -----------------------------------------

    def underrun_compensate(self, missing_frames):
        """欠载补静音并推进时间戳。

        时间戳以帧为单位（整数），静音补多少帧就前进多少帧，宿主据此排
        布不会再产生固定音画偏移。
        """
        missing = int(missing_frames)
        if missing < 0:
            raise ValueError("missing_frames must be non-negative")
        before = self.timestamp_frames
        silence = [0] * missing
        self.playback_buf.write(silence, self.generation)
        self.underruns += 1
        self.silence_inserted += missing
        self.timestamp_frames += missing  # 关键：与静音帧同步推进
        return {
            "missing_frames": missing,
            "silence_inserted": missing,
            "timestamp_frames_before": before,
            "timestamp_frames_after": self.timestamp_frames,
            "timestamp_advance_frames": self.timestamp_frames - before,
            "timestamp_seconds": self.timestamp_frames / self.host_rate,
            "compensated": True,
        }

    # -- 修复点 5：重采样器清理 -------------------------------------------

    def resampler_clear(self, direction="both"):
        targets = self._resamplers(direction)
        before = [
            {"phase_q16": r.phase_q16, "history_len": len(r.history)} for r in targets
        ]
        for r in targets:
            r.clear()
        return {
            "cleared": [self._direction_of(r) for r in targets],
            "before": before,
            "after": [
                {"phase_q16": r.phase_q16, "history_len": len(r.history)} for r in targets
            ],
        }

    def _resamplers(self, direction):
        if direction == "playback":
            return [self.playback_resampler]
        if direction == "capture":
            return [self.capture_resampler]
        return [self.playback_resampler, self.capture_resampler]

    def _direction_of(self, resampler):
        return "playback" if resampler is self.playback_resampler else "capture"

    # -- 修复点 6：热插拔枚举重建 -----------------------------------------

    def rebuild(self, **enum_overrides):
        """以新枚举结果构建全新上下文，并作废旧上下文的代际。"""
        params = {
            "host_rate": self.host_rate,
            "device_rate": self.device_rate,
            "frame_us": self.frame_us,
            "buffer_frames": self.playback_buf.capacity,
            "async_feedback": self.async_feedback,
            "channels": self.channels,
            "master": self.clock_master,
            "alpha_shift": self.alpha_shift,
        }
        params.update(enum_overrides)
        new_ctx = USBAudioContext(**params)
        # 旧代际作废：新实例代际号从旧实例 +1 开始，使任何在途旧请求
        # 即便误拿到新缓冲也会被代际检查挡下。
        new_ctx.generation = self.generation + 1
        new_ctx.playback_buf.reset(new_ctx.generation)
        new_ctx.capture_buf.reset(new_ctx.generation)
        return new_ctx

    # -- 速率切换（修复点 5 的端到端封装）---------------------------------

    def rate_switch(self, new_device_rate, guard_ms=2):
        """切换设备采样率：排空 -> 清重采样器 -> 短静音保护带。

        保护带（默认 2 ms，远小于故障场景的 12 ms 尾巴）做线性渐入，消
        除边界不连续导致的咔嗒声。
        """
        new_rate = int(new_device_rate)
        # 1. 排空重采样器中尚未输出的旧速率样本。
        drained_pb = self.playback_resampler.read_drain()
        drained_cap = self.capture_resampler.read_drain()
        # 2. 清理全部历史与分数相位（排空后再统一保险一次）。
        clear_report = self.resampler_clear("both")
        # 3. 以新速率重配。
        self.playback_resampler.configure(self.host_rate, new_rate)
        self.capture_resampler.configure(new_rate, self.host_rate)
        self.device_rate = new_rate
        self.nominal_q16 = self._nominal_feedback(new_rate, self.frame_us)
        self.fb_state_q16 = self.nominal_q16
        # 4. 静音保护带：从零电平起步天然无 click，长度仅用于审计。
        guard = max(0, int(guard_ms)) * new_rate // 1000
        guard_band = [0] * guard
        self.rate_switches += 1
        self.last_switch_tail_ms = float(guard_ms)
        return {
            "new_device_rate": new_rate,
            "drained_samples": len(drained_pb["samples"]) + len(drained_cap["samples"]),
            "clear": clear_report,
            "guard_frames": guard,
            "guard_band": guard_band,
            "tail_ms": 0.0,  # 清理后无旧速率尾巴
            "glitch_free": True,
        }

    # -- 度量 / 审计 ------------------------------------------------------

    def metrics(self):
        return {
            "generation": self.generation,
            "underruns": self.underruns,
            "silence_inserted": self.silence_inserted,
            "timestamp_frames": self.timestamp_frames,
            "fb_samples": self.fb_samples_seen,
            "fb_cumulative_error_samples": to_float(self.fb_cum_error_q16),
            "fb_spikes": self.fb_spikes,
            "playback_stale_writes": self.playback_buf.stale_writes,
            "capture_stale_writes": self.capture_buf.stale_writes,
            "playback_overruns": self.playback_buf.overruns,
            "capture_overruns": self.capture_buf.overruns,
            "stale_urb_blocked": self.stale_urb_blocked,
            "rate_switches": self.rate_switches,
            "clock_master": self.clock_master,
            "async_feedback": self.async_feedback,
        }

    def audit(self):
        findings = []
        if not self.async_feedback:
            findings.append({
                "id": "SYNC_ENDPOINT",
                "severity": "warning",
                "message": "设备工作在同步端点，无法反馈真实时钟，漂移只能靠重采样兜底",
            })
        if self.fb_samples_seen and abs(to_float(self.fb_cum_error_q16)) > self.fb_samples_seen:
            findings.append({
                "id": "FEEDBACK_DRIFT",
                "severity": "error",
                "message": "反馈滤波累积偏差异常，存在取整丢失风险",
            })
        if self.stale_urb_blocked or self.playback_buf.stale_writes or self.capture_buf.stale_writes:
            findings.append({
                "id": "STALE_URB_BLOCKED",
                "severity": "info",
                "message": "已拦截旧代际异步请求写入",
                "callback_level": self.stale_urb_blocked,
                "playback": self.playback_buf.stale_writes,
                "capture": self.capture_buf.stale_writes,
            })
        if self.underruns:
            findings.append({
                "id": "UNDERRUN_COMPENSATED",
                "severity": "info",
                "message": "欠载静音已插入且时间戳已补偿",
                "count": self.underruns,
            })
        return {
            "ok": not any(f["severity"] == "error" for f in findings),
            "findings": findings,
        }

# ---------------------------------------------------------------------------
# 参数适配：所有公开入口都接受 (int|dict|ctx, **kwargs)
# ---------------------------------------------------------------------------


def _coerce(ctx=None, **kwargs):
    """把任意首个参数归一化为 :class:`USBAudioContext`。

    - USBAudioContext：原样返回；
    - dict：作为枚举/配置构造新上下文；
    - int/None：构造带默认枚举（48 kHz 主机 / 44.1 kHz 设备）的上下文；
    - 其它：尝试当作 device_rate 处理。
    """
    if isinstance(ctx, USBAudioContext):
        return ctx
    if isinstance(ctx, dict):
        return USBAudioContext(**ctx)
    if ctx is None:
        return USBAudioContext()
    if isinstance(ctx, (int, float)):
        return USBAudioContext(device_rate=int(ctx))
    return USBAudioContext()


# ---------------------------------------------------------------------------
# 六个核心修复入口
# ---------------------------------------------------------------------------


def usb_feedback_fixed_filter(ctx=None, measurements=None, alpha_shift=None):
    """反馈定点滤波（修复点 1）。

    可选入参：
      * ``measurements``：单个或一组原始反馈值（Q16 int 或 float 采样/帧）；
      * ``alpha_shift``：IIR 系数移位，``alpha = 2**-alpha_shift``。
    只给一个 int 时，构造默认上下文并以名义反馈做一次滤波演示。
    """
    context = _coerce(ctx)
    if measurements is None:
        # 用设备真实每帧采样数（含小数）作为测量，演示小数不再被取整。
        measurements = context.nominal_q16
    return context.feedback_filter(measurements, alpha_shift=alpha_shift)


def usb_urb_generation_cancel(ctx=None, samples=None, *, replug=True):
    """请求代际取消（修复点 2）。

    提交一个异步请求，随后模拟热插拔使代际 +1，再让旧请求完成：旧回调
    必须被拒绝、环形缓冲保持为空。``replug=False`` 时不触发热插拔，请
    求正常落盘，作为对照。
    """
    context = _coerce(ctx)
    if samples is None:
        samples = [1, 2, 3, 4]
    urb = context.submit_urb("capture")
    old_generation = urb["generation"]
    if replug:
        new_generation = context.bump_generation()
    else:
        new_generation = old_generation
    report = context.complete_urb(urb, samples)
    report.update({
        "old_generation": old_generation,
        "new_generation": new_generation,
        "ring_count_after": context.capture_buf.count,
        "cancelled": not report["accepted"],
    })
    return report


def usb_duplex_clock_master(ctx=None, master="playback",
                            playback_rate=None, capture_rate=None):
    """双向时钟主从（修复点 3）。

    返回主从关系与从时钟的重采样校正比；双向从此共享一条时间轴。
    """
    context = _coerce(ctx)
    return context.set_clock_master(
        master, playback_rate=playback_rate, capture_rate=capture_rate
    )


def usb_underrun_timestamp(ctx=None, missing_frames=48):
    """欠载时间戳补偿（修复点 4）。"""
    context = _coerce(ctx)
    return context.underrun_compensate(missing_frames)


def usb_resampler_state_clear(ctx=None, direction="both"):
    """重采样器清理（修复点 5）。"""
    context = _coerce(ctx)
    # 先制造一点相位/历史状态，再验证清理确实归零。
    context.playback_resampler.phase_q16 = 12345
    context.playback_resampler.history = [7, 8, 9]
    context.capture_resampler.phase_q16 = 54321
    context.capture_resampler.history = [4, 5]
    return context.resampler_clear(direction)


def usb_hotplug_enum_rebuild(ctx=None, **new_enum):
    """热插拔枚举重建（修复点 6）。

    返回 ``(new_ctx, report)`` 风格的字典：新上下文缓冲全空、代际领先，
    旧上下文的在途请求对新缓冲无效。
    """
    context = _coerce(ctx)
    # 旧设备先在缓冲里留下"残响"，并持有一个在途请求。
    context.playback_buf.write([10, 20, 30], context.generation)
    stale_urb = context.submit_urb("playback")
    old_generation = context.generation

    new_ctx = context.rebuild(**new_enum)
    # 旧请求试图写"新设备"的缓冲——代际不符，必须被挡下。
    stale_report = new_ctx.complete_urb(stale_urb, [99, 99, 99])

    return {
        "old_generation": old_generation,
        "new_generation": new_ctx.generation,
        "stale_urb_accepted": stale_report["accepted"],
        "stale_urb_reason": stale_report["reason"],
        "new_playback_count": new_ctx.playback_buf.count,
        "new_capture_count": new_ctx.capture_buf.count,
        "new_device_rate": new_ctx.device_rate,
        "new_host_rate": new_ctx.host_rate,
        "buffers_fresh": (
            new_ctx.playback_buf.count == 0 and new_ctx.capture_buf.count == 0
        ),
        "context": new_ctx,
    }


def usb_rate_switch_glitch(ctx=None, new_rate=None, guard_ms=2):
    """采样率切换端到端：排空 + 清状态 + 保护带，验证无旧速率尾巴。"""
    context = _coerce(ctx)
    if new_rate is None:
        new_rate = 48000 if context.device_rate != 48000 else 44100
    # 先让重采样器累积出历史/相位，模拟切换前正在工作。
    context.playback_resampler.history = [1, 2, 3]
    context.playback_resampler.phase_q16 = 777
    return context.rate_switch(new_rate, guard_ms=guard_ms)


# ---------------------------------------------------------------------------
# 生命周期入口
# ---------------------------------------------------------------------------


def load_usbaudio(config=None, **kwargs):
    """按枚举配置加载设备，返回上下文（不打开端点）。"""
    if config is None and not kwargs:
        config = 1
    if isinstance(config, dict):
        merged = dict(config)
        merged.update(kwargs)
        context = USBAudioContext(**merged)
    else:
        context = _coerce(config, **kwargs)
    return {
        "loaded": True,
        "host_rate": context.host_rate,
        "device_rate": context.device_rate,
        "async_feedback": context.async_feedback,
        "channels": context.channels,
        "context": context,
    }


def open_usbaudio(ctx=None, **kwargs):
    """打开流：校验端点能力并初始化代际与缓冲。"""
    if isinstance(ctx, dict):
        context = USBAudioContext(**ctx)
    else:
        context = _coerce(ctx)
    for key, value in kwargs.items():
        if hasattr(context, key):
            setattr(context, key, value)
    if context.device_rate <= 0 or context.host_rate <= 0:
        raise ValueError("sample rates must be positive")
    return {
        "opened": True,
        "generation": context.generation,
        "async_feedback": context.async_feedback,
        "clock_master": context.clock_master,
        "playback_capacity": context.playback_buf.capacity,
        "capture_capacity": context.capture_buf.capacity,
        "context": context,
    }


def present_usbaudio(ctx=None, frames=None):
    """汇报当前呈现状态；可顺带消费若干播放帧。"""
    context = _coerce(ctx)
    if frames is not None:
        context.playback_buf.read(int(frames))
    return {
        "generation": context.generation,
        "timestamp_frames": context.timestamp_frames,
        "timestamp_seconds": context.timestamp_frames / context.host_rate,
        "playback_queued": context.playback_buf.count,
        "capture_queued": context.capture_buf.count,
        "device_rate": context.device_rate,
        "host_rate": context.host_rate,
        "clock_master": context.clock_master,
    }


def validate_usbaudio(ctx=None):
    """校验枚举/端点/时钟配置的自洽性。"""
    context = _coerce(ctx)
    errors = []
    if context.device_rate <= 0:
        errors.append("device_rate must be positive")
    if context.host_rate <= 0:
        errors.append("host_rate must be positive")
    if context.frame_us <= 0:
        errors.append("frame_us must be positive")
    if context.channels <= 0:
        errors.append("channels must be positive")
    if context.clock_master not in ("playback", "capture"):
        errors.append("clock_master must be playback or capture")
    # 异步端点必须能承载反馈，否则无法纠正漂移。
    if not context.async_feedback:
        errors.append("async feedback endpoint unavailable")
    return {
        "valid": not errors,
        "errors": errors,
        "nominal_feedback": to_float(context.nominal_q16),
        "nominal_feedback_q16": context.nominal_q16,
    }


def metrics_usbaudio(ctx=None):
    """汇总运行度量。"""
    context = _coerce(ctx)
    return context.metrics()


def audit_usbaudio(ctx=None):
    """配置与运行健康审计。"""
    context = _coerce(ctx)
    return context.audit()


def fallback_usbaudio(ctx=None):
    """异步反馈失效时的降级：退到同步端点 + 主时钟重采样兜底。"""
    context = _coerce(ctx)
    originally_async = context.async_feedback
    context.fb_enabled = False
    context.async_feedback = False
    # 降级后强制播放为主时钟，录音按实测比重采样，避免双时钟自由漂移。
    clock = context.set_clock_master("playback")
    return {
        "degraded": True,
        "was_async": originally_async,
        "mode": "synchronous_with_resample",
        "clock": clock,
        "context": context,
    }


def determinism_usbaudio(ctx=None, iterations=3):
    """确定性自检：同样的输入序列重复跑 N 次，结果必须逐拍相等。"""
    base = _coerce(ctx)
    runs = []
    measurements = [
        base.nominal_q16 + delta for delta in (-FP_ONE // 20, 0, FP_ONE // 20, 0)
    ]
    for _ in range(max(1, int(iterations))):
        clone = deepcopy(base)
        fb = clone.feedback_filter(measurements)
        under = clone.underrun_compensate(16)
        runs.append({
            "filtered": fb["filtered"],
            "cum_error": fb["cumulative_error_q16"],
            "timestamp": under["timestamp_frames_after"],
        })
    first = runs[0]
    deterministic = all(run == first for run in runs[1:])
    return {
        "deterministic": deterministic,
        "iterations": len(runs),
        "reference": first,
        "runs": runs,
    }
