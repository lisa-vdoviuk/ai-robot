# Hardware and wiring

[Setup](setup.md) · [Signal processing](architecture.md) · [Interactive CAD viewer](https://yelyzavetavdoviuk.netlify.app/robot-project.html#modelling)

The printed chassis carries four DC motors on two L298N channels. Both wheels on a side share direction and duty cycle. Reversing one wheel independently requires a wiring check. Camera input uses CSI, microphone capture uses USB and the speaker uses an I²S amplifier.

## Signal assignments

| Connection | BCM GPIO | Physical pins |
| --- | --- | --- |
| Right forward / reverse / enable | 5 / 6 / 12 | 29 / 31 / 32 |
| Left forward / reverse / enable | 16 / 26 / 13 | 36 / 37 / 33 |
| Front S2 trigger / echo | 17 / 27 | 11 / 13 |
| Rear S1 trigger / echo | 23 / 24 | 16 / 18 |
| MPU6050 SDA / SCL | 2 / 3 | 3 / 5 |
| MAX98357A BCLK / LRC / DIN | 18 / 19 / 21 | 12 / 35 / 40 |

The table follows the drive and sonar configuration in [server.py](../backend/server.py). The MPU6050 uses I²C bus 1 at 0x68. The Waveshare UPS HAT (E) supplies the Pi via USB. Power alone does not provide battery telemetry. Motors use a separate supply.

## Prototype drawing

The drawing is an overview. The battery symbol is illustrative. The USB microphone and Pi power supply are omitted. Verify both Echo paths independently before replication. Each 5 V Echo output requires its own level conversion to a Pi-compatible input. See the [GPIO Zero wiring reference](https://gpiozero.readthedocs.io/en/stable/api_input.html#distancesensor-hc-sr04).

![Prototype wiring overview](assets/wiring.png)

## Motion checks

Front sonar guards forward travel, rear sonar guards reverse and pivots check both. With clearance c in centimetres, braking begins at max(20, c + 10). Starting requires a further 5 cm. These are software thresholds. Side clearance, grip and sensing delays still matter. Test with wheels raised first.

The early €128.89 estimate included planned encoders and a different power setup. A revised total for the assembled robot has not been measured.
