"""Put the linear-rise PUND period on the AWG and leave the output running.

The period is built exactly as a run builds it (config.py + the GUI's saved
settings), with only the P rise time replaced: reset, P (linear rise over
tau), U. With the output on, the AWG repeats this period continuously and the
device is cycled until the output is switched off.

    python awg_output.py 0.5      # P rise 0.5 us: upload, output ON, leave it on
    python awg_output.py 0.4 --u-rise-us p --u-flat-us 0.5 --reset-us 2
                                  # U rise = P rise, U flat top 0.5 us, reset 2 us
    python awg_output.py --off    # output OFF (confirmed by reading it back)

The options change only this output, not config.py or the GUI settings.

Needs the instruments to itself (no run going).
"""

import argparse
import dataclasses

from total_work_bo.instruments import ArbGenerator
from total_work_bo.settings_store import load_config
from total_work_bo.waveform import build_pund_waveform, linear_controls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rise_time_us", nargs="?", type=float, help="P rise time in microseconds")
    parser.add_argument("--off", action="store_true", help="switch the AWG output off and exit")
    parser.add_argument("--u-rise-us", default=None,
                        help='U rise time in us, or "p" to follow the P rise time (default: config / GUI settings)')
    parser.add_argument("--u-flat-us", type=float, default=None, help="U flat top in us (default: config pulse_width_s)")
    parser.add_argument("--reset-us", type=float, default=None,
                        help="reset pulse width in us (default: config reset_pulse_width_s)")
    args = parser.parse_args()

    cfg = load_config()
    generator = ArbGenerator(cfg)
    if args.off:
        generator.output(False)
        print("AWG output OFF (confirmed)")
        return
    if args.rise_time_us is None:
        parser.error("give a rise time in us, or --off")

    changes = {"rise_time_s": args.rise_time_us * 1e-6}
    if args.u_rise_us is not None:
        if args.u_rise_us.lower() == "p":
            changes["u_rise_follows_p"] = True
        else:
            changes.update(u_rise_follows_p=False, u_rise_time_s=float(args.u_rise_us) * 1e-6)
    if args.u_flat_us is not None:
        changes["pulse_width_s"] = args.u_flat_us * 1e-6
    if args.reset_us is not None:
        changes["reset_pulse_width_s"] = args.reset_us * 1e-6
    cfg = dataclasses.replace(cfg, waveform=dataclasses.replace(cfg.waveform, **changes))
    arb, timing = build_pund_waveform(linear_controls(cfg.waveform, cfg.bo.rise_points), cfg.waveform)
    w = cfg.waveform
    generator.output(False)  # never upload into a running output
    generator.upload(arb)
    generator.output(True)
    if not generator.output_enabled():
        raise RuntimeError("AWG did not report its output ON")
    print(f"AWG output ON, repeating continuously: scheme {w.scheme}, reset {-w.amplitude_v:g} V / "
          f"{w.reset_pulse_width_s * 1e6:g} us, P linear 0 -> {w.amplitude_v:g} V over {args.rise_time_us:g} us, "
          f"U {w.u_rise_s * 1e6:g} us rise + {w.pulse_width_s * 1e6:g} us at {w.amplitude_v:g} V; "
          f"period {arb.duration_s * 1e6:.3f} us ({arb.voltage_v.size} points at {arb.sample_rate_hz / 1e6:g} MS/s, "
          f"{1 / arb.duration_s / 1e3:.1f} kHz), V {arb.voltage_v.min():.3f} .. {arb.voltage_v.max():.3f} V")
    print("Switch off with:  python awg_output.py --off")


if __name__ == "__main__":
    main()
