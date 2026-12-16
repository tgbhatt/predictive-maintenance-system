# Hardware

## Parts

| Group | Parts |
|---|---|
| Controller | ESP32 DevKit V1 (CP2102 USB), breadboard, jumpers |
| Sensors | MPU6050 (vibration; lookalike chip ID 0x70), INA219 (motor voltage and current, 0x40), DS18B20 waterproof probe (temperature), ACS712 20 A (heater current, 100 mV/A) |
| Power | 2 × 12 V 3S Li-ion packs, 12.6 V charger, LM2596 buck converter set to 5 V, 2 inline fuse holders with 3 A fuses, rocker switches |
| Load and faults | 12 V motor with an offset weight on the shaft, 2 × PWM knob speed controllers, 5 Ω 10 W (sag) and 22 Ω 10 W (overload) resistors, 26 SWG nichrome coil (about 7.6 Ω) on a ceramic tile, clip-on weight for imbalance |
| Passives | 4.7 kΩ (DS18B20 pull-up), 3 × 10 kΩ (ACS712 divider), 47 kΩ + 10 kΩ (supply divider), 470 µF capacitor on the 5 V rail |
| Connections | WAGO lever connectors, 18 AWG wire |

## ESP32 pin map

| Signal | Pin | Notes |
|---|---|---|
| MPU6050 SDA / SCL | 21 / 22 | I2C bus 0 (`Wire`), 100 kHz |
| INA219 SDA / SCL | 33 / 26 | I2C bus 1 (`Wire1`) |
| DS18B20 data | 18 | 4.7 kΩ pull-up to 3.3 V |
| ACS712 OUT | 34 | through a 10k (top) / 20k (bottom) divider, ratio 0.667 |
| Battery A voltage | 35 | through a 47k (top) / 10k (bottom) divider, ratio 0.175 |
| Status LED | 2 | blinks once per reading |
| 3V3 | — | powers MPU6050, INA219 logic and DS18B20 |
| GND | — | common ground with battery A |
| VIN | — | **not connected**: the ESP32 runs from USB |

## Battery A: the machine circuit

```
Battery A + → 3 A fuse → main switch → (+) bus
(+) bus → [5 Ω sag resistor ‖ bypass switch] → INA219 VIN+ → VIN− → knob 1 → motor
                                                        22 Ω + overload switch across the motor
(+) bus → LM2596 → 5 V rail (ACS712 supply, 470 µF cap)
(+) bus → 47 kΩ / 10 kΩ divider → ESP32 pin 35
```

- Bypass switch **ON** = normal. **OFF** = 5 Ω in series → voltage sag.
- Overload switch **OFF** = normal. **ON** = 22 Ω across the motor → overload.
- INA219 VIN+ and VIN− are the shunt pins, wired **in series** with the load. They are not power pins.

## Battery B: the heater circuit

```
Battery B + → 3 A fuse → knob 2 → ACS712 → nichrome coil → knob 2
```

- Fully separate from battery A and the ESP32 (no shared ground). Only the ACS712's isolated output reaches the ESP32.
- The nichrome is clamped in lever connectors, never soldered.
- The DS18B20 probe lies near the coil without touching it, under a ceramic cover.

## Safety

- Unplug both batteries and USB before rewiring.
- Boot order: heater **off**, battery A **on**, then reset the ESP32, so the ACS712 zero point is measured correctly.
- Keep the motor below about 4 o'clock on the knob, and keep hands off the coil and the 22 Ω resistor after use.
