# Periyar water-quality dataset (2024)

The local, Git-ignored input is `data/input/Periyar_Water_Quality_2024_Merged_Single_Sheet.xlsx`, supplied as the consolidated research workbook. Request an authorized copy from the project maintainers and place it at that exact relative path. Its SHA-256 is `d273da6e673e4abd32dd566c17a964e5457ca80c96610bb4cf714f53bf66520e`. The loader checks this digest before reading the worksheet. The copy is excluded from version control pending redistribution permission.

`load_periyar_2024` reads the labeled measurement table on `Periyar_2024_All_Data`. It checks 3,276 rows, 31 parameters, the absence of temperature, month values, station IDs/codes and unique month–station–parameter keys. The input order is **AMR, FAP, KUT, ELF, MUT, VET, IRE, FAU, BIN, SUC, CMRL, TCC**. For each normalized row it retains the source worksheet row, station fields, month, parameter, units, raw result and date cells, original status, qualifier, workbook and date issue.

- **Measured** values must be finite and retain their number, including measured zero.
- **BDL** receives the guide-requested normalized numerical value of zero with status `BDL`. Incompatible status/value combinations are invalid. BDL entries stay distinct from measured zero and are excluded from the initial complete-measured workload.
- **Missing or invalid** values are `NaN`. Instrument-unavailable statuses, asterisk markers, blank entries and the July single-letter flags remain visible in the retained source fields. The loader does not interpret the letters as measurements.
- **October** has 264 records with the date issue “Source date conflicts with month.” The workload uses the month key `2024-10`. Normalized sampling dates stay `NaT` and original date cells are retained.

`create_periyar_workload` selects complete measured pH (0–14, dimensionless), positive conductivity (µS/cm) and positive TDS (mg/L) for each station-month. July has six incomplete station-months (IRE, FAU, BIN, SUC, CMRL and TCC). The fixed schedule assigns month (m) rounds `1+floor((m-1)*500/12)` through `floor(m*500/12)`. July occupies rounds 251–291 and October 376–416. The 500-round workload contains **5,754 eligible reports** out of 6,000 slots. A short test uses a prefix of this schedule.

Repeated reports carry the same source rows and measurement provenance. They are simulated network traffic from a monthly observation, so their count does not increase the number of independent environmental measurements. Routing consumes report identifiers and counts with a fixed bit length. The original values and units remain available in the workload metadata.

Final schema-4 results retain the verified digest, 12-month round map, offered-per-round vector, eligible station-month matrix, parameter names and units. Full raw measurements remain in the local workbook and are excluded from saved comparison artifacts.
