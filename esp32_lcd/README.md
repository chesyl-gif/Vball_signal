# ESP32 + 16x4 I2C LCD + Two Push Buttons + Active DC Buzzer Setup

This folder contains the ESP32 firmware for two-button referee confirmation of recognized signals from `inference_referee.py` on a **16x4 I2C LCD** with an **Active DC Buzzer**.

## 1. Wiring Connections (ESP32 Dev Module)

| Component Pin | ESP32 Pin | Notes |
|---|---|---|
| LCD `GND` | `GND` | Common ground |
| LCD `VCC` | `VIN` (`5V`) | 5V supply for 16x4 backlight and contrast |
| LCD `SDA` | `GPIO 21` | Default ESP32 I2C data |
| LCD `SCL` | `GPIO 22` | Default ESP32 I2C clock |
| **Button 1** (Display Only, No Buzzer) | `GPIO 18` ↔ `GND` | Momentary push button; internal `INPUT_PULLUP` (active-LOW) |
| **Button 2** (With Buzzer + Display) | `GPIO 19` ↔ `GND` | Momentary push button; internal `INPUT_PULLUP` (active-LOW) |
| **Active DC Buzzer** (`+` / `-`) | `GPIO 25` (`+`), `GND` (`-`) | Digital cadence output (optional transistor driver if loud 5V buzzer) |

> **No external resistors are needed** for the buttons because the ESP32 uses internal `INPUT_PULLUP` resistors. If using a high-current 5V active buzzer instead of a 3.3V-compatible module, switch its `VCC` through an NPN transistor (`2N2222`/`BC547`) + `1 kΩ` base resistor from `GPIO 25`.

## 2. Signal Category Mapping (`signal_categories.json`)

The 26 classes are defined in [signal_categories.json](file:///C:/Users/orlando%20vinluan%20jr/OneDrive/Documents/for_DIGI/Vball_signal/signal_categories.json):

- **Button 1 (`GPIO 18` — Display Only, No Buzzer, 5 s):**
  `Point_Awarded`, `Ball_In`, `Ball_Out`, `Catch`, `Double_Contact`, `Ball_Touched`, `Blocking_Fault`, `Misconduct_Warning`, `Misconduct_Penalty`, `Expulsion`, `Disqualification`, `End_Of_Set_Or_Match`, `Change_Of_Ends`
- **Button 2 (`GPIO 19` — 1 s Buzzer + Display, 5 s):**
  `Four_Hits`, `Net_Touched_By_Player`, `Reaching_Beyond_The_Net`, `Penetration_Under_The_Net`, `Attack_Hit_Fault`, `Service_Order_Fault`, `Double_Fault_And_Replay`, `Delay_Warning`, `Delay_Penalty`, `Challenge_Request`, `Ball_Not_Tossed`, `Time_Out`, `Substitution`

## 3. Flash & Run

1. Open `esp32_lcd/esp32_vball_lcd/esp32_vball_lcd.ino` in **Arduino IDE**.
2. Install **LiquidCrystal I2C** (Frank de Brabander), select **ESP32 Dev Module** and your COM port, and upload at `115200` baud.
3. Close Arduino Serial Monitor so Python can open the COM port, then run:
   ```powershell
   .\venv\Scripts\python.exe inference_referee.py
   ```
   *(Pass `--port COM13` to pin a port explicitly or `--no-esp32` for PC-only testing.)*

## 4. Expected State Flow

1. **Idle / Unconfirmed:** LCD shows `REFEREE SIGNAL / READY`. Background AI predictions stay hidden.
2. **Valid Button Press:**
   - **Button 1** + Button 1 signal -> Displays signal for `5 s` (**no sound**), then returns to `READY`.
   - **Button 2** + Button 2 signal -> Pulses the Active DC Buzzer for `1 s` (`200 ms ON / 50 ms OFF / 750 ms ON`) and displays signal for `5 s`, then returns to `READY`.
3. **Safety Guards:** Wrong button, no armed signal, held buttons, and simultaneous dual presses do nothing; inputs are locked out during the `5 s` display hold.
