# RP2040 组合 HID 执行器固件

服务端通过 USB 串口发 JSON 行命令，固件转成 **键盘 + 16bit 绝对坐标鼠标** 的 HID 输出。
游戏 PC 上不需要装任何驱动（识别为标准键盘/鼠标）。

## 协议

主机 → 固件（每行一条 JSON，`\n` 结尾）：

| 命令 | 说明 |
|---|---|
| `{"op":"key_tap","key":"a","hold_ms":60}` | 按下并释放一个键 |
| `{"op":"key_down","key":"w"}` / `{"op":"key_up","key":"w"}` | 按住 / 松开（走位用） |
| `{"op":"mouse_move","x":640,"y":400}` | 绝对坐标移动，主机将像素换算成 0..32767 后发送 |
| `{"op":"mouse_click","button":"left","x":640,"y":800}` | 移动 + 点击 |
| `{"op":"stop_all"}` | 松开所有键与鼠标按钮（急停） |

固件 → 主机：`{"ok":true}` 或 `{"ok":false,"error":"..."}`。

从 1.1.1 起，点按其他键会保留持续按住的走位键。点按同一个已按住的键会返回 `key already held`。正常 `key_up` 清除看门狗标记。只有有效的 `key_down` 会刷新 5 秒计时，超时仍会释放并报告 `watchdog_release`。串口回执只表示固件处理了命令，游戏效果另由画面核验。

**1.2.0 的急停和续期**　点按键盘和鼠标期间固件持续读取串口。收到 `stop_all` 后先发送键盘和鼠标释放报告，再按原命令顺序回送 `interrupted` 和急停回执。主机等待第一个回执期间可以写入急停，读取回执仍按写入顺序进行。长按期间允许续按同一个键，换键前需先释放。支持 SHIFT 加右键拾取。

固件把报告编号和有效载荷分开传给 [Adafruit TinyUSB](https://github.com/adafruit/Adafruit_TinyUSB_Arduino/blob/master/src/arduino/hid/Adafruit_USBD_HID.cpp)，由 [TinyUSB](https://github.com/hathach/tinyusb/blob/master/src/class/hid/hid_device.c) 写入编号。端点忙时每份报告最多重试 8 毫秒。释放提交失败会回报 `release_failed`，并在主循环里继续尝试清除按键和鼠标状态。

运行 `python -m pytest -o addopts= -q tests/test_firmware_protocol.py` 检查协议。若环境提供 C++17 编译器，还会编译并运行带有模拟 USB 端点和时钟的固件测试。此测试不连接开发板。

## 编译

### PlatformIO（推荐）

```bash
cd firmware/rp2040
pio run                 # 编译
pio run -t upload       # 烧录（板子处于 BOOTSEL 或已跑过 Arduino 固件时可直接上传）
```

`platformio.ini` 已固定板型与 TinyUSB 栈，无需手工选。

### Arduino IDE

1. 板管理器装 **Raspberry Pi Pico/RP2040**（Earle Philhower core）
2. 库管理器装 **Adafruit TinyUSB Library**
3. Tools → USB Stack 选 **Adafruit TinyUSB**
4. 打开 `hid_bridge/hid_bridge.ino` → 上传

## 烧录后自检（不发任何游戏按键）

```bash
# 在服务端机器上
python tools/preflight.py            # 会向串口发一条 stop_all 探活，期望 {"ok":true}
```

或手工确认设备枚举：

```bash
# Windows
Get-PnpDevice -Class HIDClass | Where-Object {$_.FriendlyName -match "Keyboard|Mouse"}
# Linux
ls /dev/ttyACM*        # 串口
dmesg | tail -20       # 应看到 HID 设备注册
```

## 接线与注意事项

- 板子用 **USB 数据线**（不是充电线）接游戏 PC；同一根线既做串口又做 HID。
- 服务端机器接板子的串口（`config.yaml: executor.serial_port`，Windows 形如 `COM5`）。
  > 注意：一块板子同时接两台机器需要 USB 双设备方案；常见做法是板子接**游戏 PC**（出 HID），
  > 串口也走这条 USB（服务端通过 USB/IP 或网络串口访问），或改用 RPi5 HID gadget 方案。
- 首次烧录后建议先跑 `executor.backend: dryrun` 的完整闭环，确认视觉/决策无误再接真机。
- 绝对鼠标坐标系是**整块虚拟桌面**；多显示器时请把游戏放在主显示器或调整
  `capture.region` / 坐标映射。
