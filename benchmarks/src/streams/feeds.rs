//! Only `capture` contacts these public endpoints. Use the provider's time,
//! never the request time, to decide whether an observation is new.
use anyhow::{Context, Result, ensure};
use chrono::{DateTime, NaiveDateTime};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, io::Read, time::Duration};

#[derive(Debug, Copy, Clone, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Feed {
    Weather,
    Traffic,
    Bikes,
}

pub(super) const FEEDS: [Feed; 3] = [Feed::Weather, Feed::Traffic, Feed::Bikes];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) struct Reading {
    pub event_s: i64,
    pub value: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Failure {
    Network,
    Invalid,
}

const LIMIT: u64 = 512 * 1024;

impl Feed {
    pub fn url(self) -> &'static str {
        match self {
            Self::Weather => {
                "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?date=latest&station=8518750&product=air_temperature&units=metric&time_zone=gmt&format=json&application=sklearn_rust"
            }
            Self::Traffic => "https://tie.digitraffic.fi/api/tms/v1/stations/20002/data",
            Self::Bikes => "https://gbfs.urbansharing.com/oslobysykkel.no/station_status.json",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::Weather => "°C",
            Self::Traffic => "vehicles/h",
            Self::Bikes => "bikes",
        }
    }

    pub fn due(self, minute: u32) -> bool {
        self != Self::Weather || minute.is_multiple_of(3)
    }

    pub fn max_age_s(self) -> i64 {
        match self {
            Self::Weather => 18 * 60,
            Self::Traffic => 5 * 60,
            Self::Bikes => 2 * 60,
        }
    }

    pub fn valid(self, r: Reading) -> bool {
        (1_500_000_000..4_102_444_800).contains(&r.event_s)
            && match self {
                Self::Weather => (-90.0..=65.).contains(&r.value),
                Self::Traffic => (0.0..=20_000.).contains(&r.value),
                Self::Bikes => (0.0..=100_000.).contains(&r.value) && r.value.fract() == 0.,
            }
    }

    pub fn fetch(self) -> Result<Reading, Failure> {
        let bytes = self.download().map_err(|_| Failure::Network)?;
        self.parse(&bytes).map_err(|_| Failure::Invalid)
    }

    fn download(self) -> Result<Vec<u8>> {
        let req = ureq::get(self.url())
            .config()
            .https_only(true)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(12)))
            .build()
            .header("User-Agent", "sklearn-rust-education/0.1")
            .header("Accept-Encoding", "gzip");
        let mut response = match self {
            Self::Weather => req,
            Self::Traffic => req.header("Digitraffic-User", "sklearn-rust-education"),
            Self::Bikes => req.header("Client-Identifier", "sklearnrust-streambench"),
        }
        .call()?;
        ensure!(response.status().is_success(), "feed unavailable");
        let gzip = response
            .headers()
            .get("content-encoding")
            .is_some_and(|v| v == "gzip");
        let bytes = bounded(response.body_mut().as_reader())?;
        if gzip {
            bounded(GzDecoder::new(&bytes[..]))
        } else {
            Ok(bytes)
        }
    }

    fn parse(self, bytes: &[u8]) -> Result<Reading> {
        let reading = match self {
            Self::Weather => {
                #[derive(Deserialize)]
                struct Station {
                    id: String,
                }
                #[derive(Deserialize)]
                struct Measure {
                    t: String,
                    v: String,
                    f: String,
                }
                #[derive(Deserialize)]
                struct Report {
                    metadata: Station,
                    data: [Measure; 1],
                }
                let Report {
                    metadata,
                    data: [m],
                } = serde_json::from_slice(bytes)?;
                ensure!(
                    metadata.id == "8518750" && m.f == "0,0,0",
                    "flagged NOAA reading"
                );
                Reading {
                    event_s: NaiveDateTime::parse_from_str(&m.t, "%Y-%m-%d %H:%M")?
                        .and_utc()
                        .timestamp(),
                    value: m.v.parse()?,
                }
            }
            Self::Traffic => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Sensor {
                    id: u32,
                    value: Option<f64>,
                    unit: Option<String>,
                    measured_time: Option<String>,
                }
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Station {
                    id: u32,
                    sensor_values: Vec<Sensor>,
                }
                let station: Station = serde_json::from_slice(bytes)?;
                let mut counters = station.sensor_values.into_iter().filter(|s| s.id == 5116);
                let counter = counters.next().context("missing direction 1 flow")?;
                ensure!(
                    station.id == 20002
                        && counters.next().is_none()
                        && counter.unit.as_deref() == Some("kpl/h"),
                    "unexpected traffic sensor"
                );
                Reading {
                    event_s: DateTime::parse_from_rfc3339(
                        &counter.measured_time.context("no time")?,
                    )?
                    .timestamp(),
                    value: counter.value.context("no flow")?,
                }
            }
            Self::Bikes => {
                #[derive(Deserialize)]
                struct Station {
                    station_id: String,
                    is_installed: bool,
                    num_bikes_available: u32,
                }
                #[derive(Deserialize)]
                struct Network {
                    stations: Vec<Station>,
                }
                #[derive(Deserialize)]
                struct Report {
                    last_updated: i64,
                    data: Network,
                }
                let report: Report = serde_json::from_slice(bytes)?;
                let mut seen = HashSet::new();
                let mut total = 0_u64;
                for station in report.data.stations.into_iter().filter(|s| s.is_installed) {
                    ensure!(
                        !station.station_id.is_empty() && seen.insert(station.station_id),
                        "invalid station ID"
                    );
                    total += u64::from(station.num_bikes_available);
                }
                ensure!(!seen.is_empty(), "no installed stations");
                Reading {
                    event_s: report.last_updated,
                    value: total as f64,
                }
            }
        };
        ensure!(self.valid(reading), "reading out of range");
        Ok(reading)
    }
}

fn bounded(input: impl Read) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    input.take(LIMIT + 1).read_to_end(&mut data)?;
    ensure!(data.len() as u64 <= LIMIT, "feed too large");
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_requires_a_clean_reading_from_the_right_station() -> Result<()> {
        let raw = r#"{"metadata":{"id":"8518750"},"data":[{"t":"2026-12-14 21:00","v":"14.7","f":"0,0,0"}]}"#;
        let r = Feed::Weather.parse(raw.as_bytes())?;
        assert_eq!((r.event_s, r.value), (1797282000, 14.7));
        for (from, to) in [
            ("8518750", "1234567"),
            ("0,0,0", "0,1,0"),
            ("14.7", "NaN"),
            ("21:00", "25:00"),
        ] {
            assert!(
                Feed::Weather
                    .parse(raw.replace(from, to).as_bytes())
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn traffic_uses_the_measurement_time_and_right_direction() -> Result<()> {
        let raw = r#"{"id":20002,"dataUpdatedTime":"2026-12-14T21:05:30Z","sensorValues":[
            {"id":5119,"value":360},
            {"id":5116,"value":144,"unit":"kpl/h","measuredTime":"2026-12-14T23:00:00+02:00"}]}"#;
        let r = Feed::Traffic.parse(raw.as_bytes())?;
        assert_eq!((r.event_s, r.value), (1797282000, 144.));
        for (from, to) in [
            ("5119", "5116"),
            ("kpl/h", "km/h"),
            ("5116", "5122"),
            ("144", "-1"),
        ] {
            assert!(
                Feed::Traffic
                    .parse(raw.replace(from, to).as_bytes())
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn bike_aggregate_rejects_duplicate_ids_and_bounded_input_rejects_truncation() -> Result<()> {
        let raw = r#"{"last_updated":1797282000,"data":{"stations":[
            {"station_id":"A","is_installed":true,"num_bikes_available":9},
            {"station_id":"B","is_installed":false,"num_bikes_available":10},
            {"station_id":"C","is_installed":true,"num_bikes_available":3}]}}"#;
        assert_eq!(Feed::Bikes.parse(raw.as_bytes())?.value, 12.);
        assert!(Feed::Bikes.parse(raw.replace('C', "A").as_bytes()).is_err());
        assert!(Feed::Bikes.parse(&raw.as_bytes()[..raw.len() - 1]).is_err());
        assert!(bounded(std::io::repeat(0)).is_err());
        Ok(())
    }
}
