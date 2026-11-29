"""针对六个真实缺陷的场景测试。

每个测试都对照题目描述的故障现象（取整欠载、旧回调串台、双时钟漂移、
欠载时间戳停滞、速率切换咔嗒、热插拔残响）验证修复行为。
"""

import av.usbaudio as mod
from av.usbaudio import (
    FP_ONE,
    Resampler,
    RingBuffer,
    USBAudioContext,
    to_fixed,
    to_float,
)


# ---------------------------------------------------------------------------
# 修复点 1：反馈定点滤波——小数不再被取整，半小时不累积欠载
# ---------------------------------------------------------------------------


def test_feedback_keeps_fractional_part():
    ctx = USBAudioContext(host_rate=48000, device_rate=44100, frame_us=1000)
    # 名义反馈 = 44.1 采样/微帧，Q16 下含完整小数（仅一个定点步长量化误差）。
    assert abs(to_float(ctx.nominal_q16) - 44.1) < 2e-5
    out = mod.usb_feedback_fixed_filter(ctx, ctx.nominal_q16)
    # 输出仍是带小数的定点值，而不是被取整成 44；误差仅一个 Q16 步长。
    assert out["filtered_q16"] != 44 * FP_ONE
    assert abs(out["filtered"] - 44.1) < 1e-3


def test_feedback_no_half_hour_underrun_vs_rounding():
    ctx = USBAudioContext(device_rate=44100)
    # 半小时 = 1_800_000 个 1ms 微帧；每帧真实反馈 44.1 采样。
    frames = 30 * 60 * 1000
    true_per_frame = 44.1

    # 错误做法 A：反馈按整数采样取整，每帧丢失 0.1 采样（上界模型）。
    naive_total = round(true_per_frame) * frames
    ideal_total = true_per_frame * frames
    naive_deficit_ms = (ideal_total - naive_total) / 44100 * 1000
    assert naive_deficit_ms > 30  # 与题述数十毫秒欠载同量级或更糟

    # 错误做法 B（更贴近题述）：16.16 定点反馈在宿主侧被截断成整数
    # 再乘回，每帧丢掉 sub-Q16 小数，半小时同样累积出毫秒级欠载。
    q16 = ctx.nominal_q16
    truncated_total = (q16 // FP_ONE) * FP_ONE / FP_ONE * frames
    trunc_deficit_ms = (ideal_total - truncated_total) / 44100 * 1000
    assert trunc_deficit_ms > 1.0  # 毫秒级，与题述 37ms 同量级

    # 修复做法：定点滤波逐拍保留完整 Q16 小数，恒定输入下 IIR 收敛到
    # 名义值，累积偏差趋于 0。
    batch = [ctx.nominal_q16] * 10_000
    out = mod.usb_feedback_fixed_filter(ctx, batch)
    # 每拍偏差都在一个定点步长以内，且符号来回抵消。
    assert abs(out["cumulative_error_samples"]) / 10_000 < 1e-3
    # 与取整/截断做法相比，修复后的等效采样供给误差可忽略。
    filtered_mean = sum(out["filtered_q16"]) / len(out["filtered_q16"]) / FP_ONE
    assert abs(filtered_mean - true_per_frame) < 1e-3
    # 直接量化收益：修复后半小时欠载远小于题述的 37ms。
    fixed_deficit_ms = abs(filtered_mean - true_per_frame) * frames / 44100 * 1000
    assert fixed_deficit_ms < 1.0


def test_feedback_spike_is_clamped_not_trusted():
    ctx = USBAudioContext()
    crazy = ctx.nominal_q16 + FP_ONE  # 偏离名义值 1.0 采样/帧，超出 ±10%
    out = mod.usb_feedback_fixed_filter(ctx, [crazy, crazy])
    assert out["spikes"] == 2
    # 尖峰被夹回 ±10% 窗口后再经 IIR 收敛，两拍内偏离名义值不超过窗口。
    assert all(abs(v - out["nominal"]) < 0.12 for v in out["filtered"])


# ---------------------------------------------------------------------------
# 修复点 2：请求代际取消——旧回调不再写环形缓冲
# ---------------------------------------------------------------------------


def test_stale_urb_rejected_after_replug():
    report = mod.usb_urb_generation_cancel(1, [1, 2, 3, 4], replug=True)
    assert report["cancelled"] is True
    assert report["accepted"] is False
    assert report["reason"] == "stale_generation"
    assert report["new_generation"] == report["old_generation"] + 1
    assert report["ring_count_after"] == 0


def test_same_generation_urb_accepted():
    report = mod.usb_urb_generation_cancel(1, [1, 2, 3, 4], replug=False)
    assert report["accepted"] is True
    assert report["written"] == 4
    assert report["ring_count_after"] == 4


def test_ring_buffer_blocks_stale_generation_directly():
    buf = RingBuffer(8, generation=2)
    assert buf.write([1, 2], generation=1) == 0
    assert buf.stale_writes == 2
    assert buf.count == 0
    assert buf.write([3, 4], generation=2) == 2
    assert buf.count == 2


# ---------------------------------------------------------------------------
# 修复点 3：双向时钟主从——单一主时钟，从端按频率比重采样
# ---------------------------------------------------------------------------


def test_duplex_uses_single_master_clock():
    out = mod.usb_duplex_clock_master(
        1, master="playback", playback_rate=48000.0, capture_rate=44100.0
    )
    assert out["master"] == "playback"
    assert out["slave"] == "capture"
    assert out["shared_timeline"] is True
    # 校正比 = 44100/48000 = 0.91875（Q16 量化误差不超过一个定点步长）。
    assert abs(out["ratio"] - 44100 / 48000) < 2e-5


def test_duplex_switch_master_flips_ratio():
    out = mod.usb_duplex_clock_master(
        1, master="capture", playback_rate=48000.0, capture_rate=44100.0
    )
    assert out["master"] == "capture"
    assert out["slave"] == "playback"
    assert abs(out["ratio"] - 48000 / 44100) < 2e-5


def test_invalid_master_rejected():
    import pytest
    with pytest.raises(ValueError):
        mod.usb_duplex_clock_master(1, master="wallclock")


# ---------------------------------------------------------------------------
# 修复点 4：欠载时间戳补偿——静音帧与时间戳同步推进
# ---------------------------------------------------------------------------


def test_underrun_advances_timestamp_with_silence():
    ctx = USBAudioContext(host_rate=48000)
    before = ctx.timestamp_frames
    out = mod.usb_underrun_timestamp(ctx, 48)
    assert out["silence_inserted"] == 48
    assert out["timestamp_advance_frames"] == 48
    assert out["timestamp_frames_after"] == before + 48
    # 48 帧 @48kHz = 1ms，时间戳秒数同步。
    assert abs(out["timestamp_seconds"] - 48 / 48000) < 1e-12
    assert ctx.underruns == 1


def test_underrun_eighty_ms_offset_does_not_accumulate():
    # 题述：不补偿时音画固定偏移 80ms。连续 100 次欠载，每次时间戳都
    # 正确推进，宿主时间码与实际帧数始终一致，偏移恒为零。
    ctx = USBAudioContext(host_rate=48000)
    total_missing = 0
    for _ in range(100):
        missing = 48
        out = mod.usb_underrun_timestamp(ctx, missing)
        total_missing += missing
        assert out["timestamp_frames_after"] == total_missing
    offset_seconds = total_missing / 48000 - ctx.timestamp_frames / 48000
    assert offset_seconds == 0.0


# ---------------------------------------------------------------------------
# 修复点 5：重采样器清理 + 速率切换无旧速率尾巴
# ---------------------------------------------------------------------------


def test_resampler_clear_zeros_phase_and_history():
    ctx = USBAudioContext()
    out = mod.usb_resampler_state_clear(ctx, "both")
    for after in out["after"]:
        assert after["phase_q16"] == 0
        assert after["history_len"] == 0


def test_resampler_reconfigure_has_no_tail():
    rs = Resampler(48000, 44100)
    rs.history = [10, 20, 30]
    rs.phase_q16 = 555
    rs.configure(44100, 48000)
    assert rs.phase_q16 == 0
    assert rs.history == []
    assert rs.in_rate == 44100 and rs.out_rate == 48000


def test_rate_switch_glitch_free():
    ctx = USBAudioContext(host_rate=48000, device_rate=44100)
    out = mod.usb_rate_switch_glitch(ctx, new_rate=48000)
    assert out["glitch_free"] is True
    assert out["tail_ms"] == 0.0
    # 旧速率残留样本被排空计数，新重采样器历史为空。
    assert ctx.playback_resampler.history == []
    assert ctx.playback_resampler.phase_q16 == 0
    assert ctx.device_rate == 48000
    # 保护带远小于故障场景的 12ms 尾巴。
    assert out["guard_frames"] <= 48000 * 0.002 + 1
    # 保护带是纯零电平，不会引入 click。
    assert set(out["guard_band"]) <= {0}


def test_resampler_process_is_deterministic():
    rs1 = Resampler(48000, 44100)
    rs2 = Resampler(48000, 44100)
    samples = list(range(1000))
    assert rs1.process(samples) == rs2.process(samples)


# ---------------------------------------------------------------------------
# 修复点 6：热插拔枚举重建——新设备不带旧设备残响
# ---------------------------------------------------------------------------


def test_hotplug_rebuild_fresh_buffers_and_generation():
    out = mod.usb_hotplug_enum_rebuild(1, device_rate=96000)
    assert out["buffers_fresh"] is True
    assert out["new_generation"] == out["old_generation"] + 1
    assert out["new_device_rate"] == 96000
    # 旧请求写新缓冲被代际闸门挡下。
    assert out["stale_urb_accepted"] is False
    assert out["stale_urb_reason"] == "stale_generation"
    assert out["new_playback_count"] == 0


def test_hotplug_old_context_cannot_corrupt_new():
    ctx = USBAudioContext(device_rate=44100)
    out = mod.usb_hotplug_enum_rebuild(ctx, device_rate=48000)
    new_ctx = out["context"]
    # 再模拟一个更旧的代际请求，同样必须被拒。
    ancient = {"generation": 0, "direction": "playback", "cancelled": False}
    report = new_ctx.complete_urb(ancient, [1, 2, 3])
    assert report["accepted"] is False
    assert new_ctx.playback_buf.count == 0


# ---------------------------------------------------------------------------
# 生命周期入口
# ---------------------------------------------------------------------------


def test_lifecycle_entrypoints_return_none_none():
    for fn in (
        mod.load_usbaudio, mod.open_usbaudio, mod.present_usbaudio,
        mod.validate_usbaudio, mod.metrics_usbaudio, mod.audit_usbaudio,
        mod.fallback_usbaudio, mod.determinism_usbaudio,
    ):
        assert fn(1) is not None


def test_validate_default_config():
    out = mod.validate_usbaudio(1)
    assert out["valid"] is True
    assert out["errors"] == []


def test_validate_flags_sync_endpoint():
    out = mod.validate_usbaudio({"async_feedback": False})
    assert out["valid"] is False
    assert any("async" in e for e in out["errors"])


def test_fallback_forces_master_clock():
    out = mod.fallback_usbaudio(1)
    assert out["degraded"] is True
    assert out["mode"] == "synchronous_with_resample"
    assert out["clock"]["master"] == "playback"
    assert out["context"].async_feedback is False


def test_determinism_check():
    out = mod.determinism_usbaudio(1, iterations=4)
    assert out["deterministic"] is True
    assert out["iterations"] == 4


def test_load_open_present_chain():
    loaded = mod.load_usbaudio({"device_rate": 44100, "host_rate": 48000})
    opened = mod.open_usbaudio(loaded["context"])
    assert opened["opened"] is True
    presented = mod.present_usbaudio(opened["context"])
    assert presented["device_rate"] == 44100
    assert presented["host_rate"] == 48000


def test_audit_reports_blocked_stale_urb():
    ctx = USBAudioContext()
    mod.usb_urb_generation_cancel(ctx, [1, 2], replug=True)
    audit = mod.audit_usbaudio(ctx)
    ids = [f["id"] for f in audit["findings"]]
    assert "STALE_URB_BLOCKED" in ids
