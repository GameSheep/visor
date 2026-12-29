struct Adafruit_USBD_HID {
  std::vector<std::vector<uint8_t>> reports;
  int busy = 0;
  void setPollInterval(int) {}
  void setReportDescriptor(const uint8_t*, size_t) {}
  void begin() {}
  bool sendReport(uint8_t id, const uint8_t* data, size_t n) {
    assert((id == 1 && n == 8) || (id == 2 && n == 6));
    if (busy > 0) { --busy; return false; }
    reports.emplace_back(1, id);
    reports.back().insert(reports.back().end(), data, data + n);
    return true;
  }
};
