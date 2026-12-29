// Host-only test harness. No USB or system input.
#include "../../../firmware/rp2040/hid_bridge/hid_bridge.ino"

const std::string ok = "{\"ok\":true}\n";
const std::string interrupted = "{\"ok\":false,\"error\":\"interrupted\"}\n";
void command(const String& op, const String& key = "") {
  Serial.buf.clear();
  assert(handle_line(String("{\"op\":\"") + op + "\",\"key\":\"" + key + "\",\"hold_ms\":1200}"));
}

int main() {
  setup();
  auto& r = usb_hid.reports;
  command("key_down", "W");
  assert(Serial.buf == ok && hold_dirty);
  for (int i=0; i<4; ++i) {
    delay(2200);
    watchdog_tick();
    assert(hold_dirty);
    command("key_down", "W");
    assert(Serial.buf == ok && r.back()[3] == 0x1a);
  }
  auto t = last_rx_ms;
  command("key_tap", "LEFT");
  assert(Serial.buf.empty() && r.back()[3] == 0x1a && r.back()[4] == 0x50);
  delay(1199); watchdog_tick(); assert(Serial.buf.empty());
  delay(1); watchdog_tick();
  assert(Serial.buf == ok && r.back()[3] == 0x1a && !r.back()[4] && last_rx_ms == t);
  command("key_tap", "W");
  assert(Serial.buf.find("already held") != std::string::npos);
  command("key_up", "W");
  delay(6000); watchdog_tick();
  assert(!hold_dirty && !r.back()[3] && Serial.buf == ok);

  for (auto op : {"key_tap", "mouse_click"}) {
    command("key_down", "SHIFT");
    assert(Serial.buf == ok && r.back()[1] == 2);
    command(op, "LEFT");
    assert(Serial.buf.empty());
    delay(15);
    usb_hid.busy = 2;
    command("stop_all");
    assert(Serial.buf == interrupted + ok && !hold_dirty && !press_ms);
    assert(r[r.size()-2][0] == 1 && !r[r.size()-2][1] && !r[r.size()-2][3]);
    assert(r.back()[0] == 2 && !r.back()[1]);
    delay(6000); watchdog_tick();
    assert(Serial.buf == interrupted + ok);
  }

  clock_ms = UINT32_MAX - 2000;
  command("key_down", "W");
  delay(4799); command("key_tap", "LEFT"); watchdog_tick(); assert(hold_dirty);
  delay(201); watchdog_tick();
  assert(!hold_dirty && !press_ms && Serial.buf.find("watchdog_release") != std::string::npos);
  Serial.buf.clear(); watchdog_tick(); assert(Serial.buf.empty());
  command("key_down", "W");
  usb_hid.busy = 16;
  command("stop_all");
  assert(release_pending && Serial.buf.find("release_failed") != std::string::npos);
  watchdog_tick(); assert(!release_pending && !r[r.size()-2][3]);
  std::cout << "PASS renewal, tap, shift, stop, rollover, watchdog, HID busy/retry\n";
}
