# Main figure: landscape, waveforms, cost of switching and work surface

Everything needed to redraw the figure is in this folder:

```
python plot_main_figure.py      needs numpy, pandas, matplotlib; writes main_figure.png and main_figure.pdf here
```

Colours, sizes and layout are at the top of the script and in `main()`.

## Panels and their data (`data/`)

| Panel | Shows | File |
|---|---|---|
| a, b | Work of the P pulse over the linear rise's, W/W_lin, at 0.4 and 10 µs | `panels_abcd_maps.csv` |
| c, d | U charge over the linear rise's, Q_U/Q_U,lin, on the same map. 1.02 (white) is the limit for "fully switched" | `panels_abcd_maps.csv` |
| a–e, h, i | Linear rise (square) and best shape at each rise time (star) | `markers.csv` |
| e | The waveform at a grid of points of the map | `panel_e_waveforms.csv` |
| e, inset | PC1 and PC2: voltage added per 1 V along each axis | `panel_e_inset_PC_waveforms.csv` |
| f, g | Predicted against measured Q_U and W of shapes the model was not fitted to | `panels_fg_test_shapes.csv` (drawn: `shown` = True) |
| h, i | Every measured shape, and the lowest work found, against the net polarization switched | `panels_hi_measured_shapes.csv`, `panels_hi_lowest_work.csv` |
| j | Lowest work against rise time and net polarization switched | `panel_j_surface.csv`, `panel_j_lines.csv` (fit at the measured rise times), `panel_j_points.csv` (measured) |
| axis labels | Share of the variance on PC1 and PC2; mean shape and components | `pca.csv` |

`data/SOURCES.txt` lists the measurement folders behind these files.

## How to read the numbers

- **Column names:** `W_over_Wlin` and `QU_over_QUlin` are ratios to the linear rise of the same rise time; `PC1_V`, `PC2_V` are in volts;
  `c1_V` to `c8_V` are the 8 Bernstein coefficients of a waveform; `t_over_tau` is time over the rise time.
- **Maps (a–d)** are model predictions, not single measurements: one Gaussian process per rise time, fitted to all shapes of the optimization
  runs, each shape described by its voltage at 8 evenly spaced times.
  - Rows with `beyond_search_range_V` > 0 lie outside the allowed waveforms. The model extrapolates there, so the figure leaves them blank.
  - The best shapes do not lie exactly on the plane; the stars show their projection. W and Q_U in `markers.csv` are the measured values.
- **PC1 and PC2:** PCA of the best shape at each of the 7 rise times and the linear rise, centred on their mean.
- **Net switched** = (Q_U with P at 0 V − Q_U) / (Q_U with P at 0 V − Q_U,lin): 0 % is P held at 0 V, 100 % is the linear rise.
  It comes from the U charge, not from integrating the P current.
- **f, g:** left out are shapes with W/W_lin ≥ 1.2 and shapes the model itself marks as unreliable (`reliable` = False).
  The numbers in the panels are median errors.
- **Surface (j):** a smooth fit, interpolated between the measured rise times. It is a guide, not a measured limit.
- **Blue patches in c:** Q_U errors at 0.4 µs are about 3 %, more than the whole blue range (0.98 to 1.02), so they are not real structure.

## Making the data files again

From the measurements, with the analysis code (`https://github.com/YuejunShen/Ferroelectric_PUND_total_work_BO`):

```
python -m total_work_bo.plots.main_figure <sweep folder> --cost <cost-of-switching folder> --test <test folder> --package <this folder>
```

The three folders are the ones in `data/SOURCES.txt`.
