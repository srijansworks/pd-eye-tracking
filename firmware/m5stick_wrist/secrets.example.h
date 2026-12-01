// Copy to secrets.h (git-ignored) and fill in. The laptop running
// `python -m pdml.wrist_stream` must be on the same Wi-Fi network.
#pragma once
#define WIFI_SSID "your-network"
#define WIFI_PASS "your-password"
#define HOST_IP   "192.168.1.50"   // the laptop's IP address (System Settings > Wi-Fi > Details)
#define HOST_PORT 5005
#define WRIST     "left"           // "left" or "right": which wrist this stick is strapped to
