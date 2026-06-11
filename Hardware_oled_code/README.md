# StayTuned — Attention Screen Hardware Setup

This directory contains the code and wiring specifications for the physical alert display and buzzer alert setup, designed for the StayTuned real-time attention tracking system.

It uses a **LilyGO T-SIM7000G ESP32 board** connected to a **0.96" SSD1306 OLED screen** over I2C and a **piezo buzzer** to issue warnings when a student or driver is distracted.

This is the **hardware alert channel** for StayTuned. The software alert path lives in `Combined/multimodal_attention_detector.py --live` (on-screen red overlay + console message). The ESP32 firmware runs standalone today; a future UART/Bluetooth bridge could connect it to the Python fusion layer.

See also: [`../README.md`](../README.md) · [`../Combined/README_combined.md`](../Combined/README_combined.md)

---

## 🔌 1. Wiring & Pin Configuration

The entire display + buzzer alerts hardware is wired using only 6 connections, leaving all other ESP32 GPIOs available for sensor additions, cellular/GPS modems, or external storage.

### OLED Display to LilyGO T-SIM7000G (I2C)

| OLED Pin | LilyGO T-SIM7000G GPIO | Wire Color (Standard) | Description |
| :--- | :--- | :--- | :--- |
| **GND** | GND | Black | Ground |
| **VCC** | 3.3V | Red | Power (3.3V is safest) |
| **SDA** | GPIO 21 (Wire_SDA) | Blue | I2C Data |
| **SCL** | GPIO 22 (Wire_SCL) | Yellow | I2C Clock |

### Piezo Buzzer to LilyGO T-SIM7000G

| Buzzer Pin | LilyGO T-SIM7000G GPIO | Description |
| :--- | :--- | :--- |
| **Buzzer + (Long leg)** | GPIO 25 (LEDC Signal) | Signal drive from ESP32 |
| **Buzzer - (Short leg)** | GND | Ground return |

> [!NOTE]
> * **Active Buzzers**: Just need a `HIGH` or `LOW` state. If using an active buzzer, set `BUZZER_TYPE_ACTIVE` to `true` in the code.
> * **Passive Buzzers**: Need a square wave frequency tone. If using a passive buzzer, set `BUZZER_TYPE_ACTIVE` to `false` (default) and adjust the resonant peak tone in the code (`BUZZER_FREQ = 2000` Hz).

---

## 🛠️ 2. Hardware Specifications

### SSD1306 OLED Display (0.96")
* **Driver chip**: SSD1306
* **Resolution**: 128 x 64 pixels
* **Colors**: Two-zone physical monochrome (top 16 rows are yellow, bottom 48 rows are blue).
* **Interface**: I2C (address `0x3C`)
* **Operating voltage**: 3.3V to 5V (onboard regulator)
* **Current draw**: ~8 mA typical, up to ~20 mA peak

### LilyGO T-SIM7000G ESP32 Board
* **MCU**: ESP32-WROVER-B (Xtensa LX6 dual-core, 240 MHz)
* **SRAM / PSRAM**: 520 KB / 8 MB
* **Flash**: 4 MB SPI flash
* **Cellular Modem**: SIM7000G (LTE Cat-M1/NB-IoT, GPRS, GNSS)
* **SD Card slot**: Onboard microSD slot (integrated)
* **USB-to-Serial**: CP2104 (requires Silicon Labs driver on Windows)

---

## 💻 3. Software Installation & Board Flashing

To build and compile the code (`oled_pay_attention.ino`), follow these steps using the **Arduino IDE**:

### 1. Install Required Libraries
Open Arduino IDE -> Tools -> Manage Libraries and search for and install:
- **Adafruit GFX Library** (by Adafruit)
- **Adafruit SSD1306** (by Adafruit)
- *Note: `Adafruit BusIO` will auto-install as a dependency.*

### 2. Configure ESP32 Board Manager
1. Go to File -> Preferences.
2. In the "Additional Board Manager URLs" field, paste:
   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```
3. Go to Tools -> Board -> Boards Manager, search for `esp32`, and install **esp32 by Espressif Systems**.

### 3. Flash Configuration
Set the following settings under the Arduino IDE **Tools** menu:
- **Board**: `ESP32 Wrover Module`
- **Upload Speed**: `921600` (or `115200` if upload fails)
- **Flash Frequency**: `80MHz`
- **Partition Scheme**: `Huge APP (3MB No OTA/1MB SPIFFS)`
- **Port**: Select the COM port corresponding to your plugged-in board (requires the Silicon Labs CP210x USB driver).

Connect the board via a data-capable USB-C cable and click **Upload**.

---

## 🔍 4. Quick Diagnostics

### OLED Display Stays Blank
- Double check SDA and SCL are not swapped.
- Check VCC connection is firmly on 3.3V and GND is connected.
- Make sure `Wire.begin(21, 22)` is executed in `setup()`.
- Upload a simple I2C Scanner sketch to ensure the display is detected at address `0x3C`.

### Buzzer Does Not Beep
- Verify polarity (longer positive leg to GPIO 25, shorter negative leg to GND).
- Toggle `BUZZER_TYPE_ACTIVE` between `true` and `false` to match your active/passive hardware buzzer type.
- Try different frequencies (e.g. 1000 - 3000 Hz) to find the resonant peak of your piezo buzzer.
