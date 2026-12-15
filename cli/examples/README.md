# CSV examples

For the trip and clustering workflows see
[Train from CSV](../../README.md#train-from-csv).

`traffic.csv` contains the 36 accepted road readings in the
[development recording](../../benchmarks/fixtures/streams.jsonl).
Source: **Fintraffic / [digitraffic.fi](https://www.digitraffic.fi/en/terms-of-service/)**,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted
UTC measurement times as Unix seconds and rolling five-minute flow in
vehicles/hour from station 20002 in Espoo, sensor 5116. The file excludes
repeated timestamps, predictions and receipt times.

[Forecast this series or try your own →](../../docs/streams/README.md#try-your-own-csv)
