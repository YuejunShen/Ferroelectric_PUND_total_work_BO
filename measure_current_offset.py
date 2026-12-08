"""Measure the scope's DC offsets on the current and voltage channels.

The AWG plays a waveform that is 0 V everywhere with its output on (the
device connected and driven as in a run, at 0 V; the sync output triggers the
scope), the scope captures with exactly the channel settings of a run
(config.py: V/div, channel offsets, 50 ohm, HRESOLUTION, averaging), and
CAPTURES traces are averaged. With 0 V applied the true current is zero, so
the readings are the offsets. The output is switched off afterwards.

Every run already does this at its start and uses its own values; this
script is only a check on its own (e.g. after changing a cable or V/div, to
update InstrumentConfig.expected_current_zero_offset_a / expected_voltage_
zero_offset_v, which only feed a warning). Run it while nothing else uses the
instruments.
"""

import datetime as dt
import json

from total_work_bo.settings_store import load_config
from total_work_bo.instruments import measure_zero_offsets

CAPTURES = 10  # each averaged average_count times by the scope
SETTLE_S = 5.0  # 0 V applied before the first capture


def main() -> None:
    cfg = load_config()
    inst = cfg.instruments
    print(f"AWG on at 0 V, settling {SETTLE_S:g} s ...")
    offsets = measure_zero_offsets(cfg, captures=CAPTURES, settle_s=SETTLE_S)
    i0, v0 = offsets["current_zero_offset_a"], offsets["voltage_zero_offset_v"]
    print(f"\nCurrent offset I0 = {i0 * 1e6:+.3f} uA (std {offsets['current_std_a'] * 1e6:.3f} uA) = "
          f"{i0 / cfg.device.effective_current_gain_a_per_v * 1e3:+.3f} mV at the scope input "
          f"({inst.current_scale_v_per_div * 1e3:g} mV/div)")
    print(f"Voltage offset V0 = {v0 * 1e3:+.3f} mV (std {offsets['voltage_std_v'] * 1e3:.3f} mV) "
          f"at {inst.voltage_scale_v_per_div:g} V/div")
    print(f"(expected, for the warning only: I0 = {inst.expected_current_zero_offset_a * 1e6:+.3f} uA, "
          f"V0 = {inst.expected_voltage_zero_offset_v * 1e3:+.3f} mV)")
    path = cfg.data_mother_path / f"scope_offset_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**offsets, "awg_output": "on, 0 V", "captures": CAPTURES,
                                "current_scale_v_per_div": inst.current_scale_v_per_div,
                                "voltage_scale_v_per_div": inst.voltage_scale_v_per_div,
                                "average_count": inst.average_count}, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
