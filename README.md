# pairwise-usbaudio-async-feedback

## 领域

游戏、图形与多媒体

## 主题

USB 音频异步反馈与采样率漂移

## 说明

反馈定点滤波、请求代际取消、双向时钟主从。

初始状态下 `av/usbaudio.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
