//! Small, self-contained SVG figures for the Rust notebooks and playbook.
pub use sklearn_rust;
use sklearn_rust::{
    Matrix, Vector,
    cluster::Clusters,
    decomposition::Projection,
    feature_selection::{FeatureSelection, Selected, VarianceMask},
};
use std::fmt::Write;

const MINT: &str = "#91e8d0";
const ORANGE: &str = "#ff875a";
const TEXT: &str = "#f5f1e9";
const MUTED: &str = "#adbac0";
const GRID: &str = "#303c42";
const BG: &str = "#101619";

pub struct Chart {
    pub summary: String,
    pub svg: String,
}

impl Chart {
    /// Evcxr displays the SVG inline. No server, fonts or JavaScript required.
    pub fn show(&self) {
        println!(
            "EVCXR_BEGIN_CONTENT image/svg+xml\n{}\nEVCXR_END_CONTENT",
            self.svg
        );
    }
}

/// Play a single sweep in an Evcxr cell. The final chart is also the
/// fallback in viewers that disable animation or prefer reduced motion.
pub fn play(frames: &[Chart]) {
    let Some((last, earlier)) = frames.split_last() else {
        return;
    };
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="480" height="308" viewBox="0 0 480 308"><title>{}</title><style>@media(prefers-reduced-motion:reduce){{.step{{display:none}}}}</style>{}"#,
        last.summary, last.svg
    );
    let ms = 5500 / frames.len();
    for (i, chart) in earlier.iter().enumerate() {
        write!(svg,r#"<g class="step" visibility="hidden"><set attributeName="visibility" to="visible" begin="{}ms" dur="{ms}ms"/>{}</g>"#,i*ms,chart.svg).unwrap();
    }
    println!("EVCXR_BEGIN_CONTENT image/svg+xml\n{svg}</svg>\nEVCXR_END_CONTENT");
}

#[derive(Default)]
struct Plot(String);

impl Plot {
    fn finish(self, summary: String) -> Chart {
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="480" height="308" viewBox="0 0 480 308" font-family="monospace" font-size="16" fill="{MUTED}"><title>{summary}</title><rect width="480" height="308" rx="14" fill="{BG}"/>{}</svg>"#,
            self.0
        );
        Chart { summary, svg }
    }

    fn label(&mut self, x: f64, y: f64, anchor: &str, color: &str, text: &str) {
        write!(
            self.0,
            r#"<text x="{x:.1}" y="{y:.1}" text-anchor="{anchor}" fill="{color}">{text}</text>"#
        )
        .unwrap();
    }

    fn line(&mut self, a: (f64, f64), b: (f64, f64), color: &str, width: f64) {
        let ((x, y), (u, v)) = (a, b);
        write!(
            self.0,
            r#"<path d="M{x:.1} {y:.1}L{u:.1} {v:.1}" stroke="{color}" stroke-width="{width}"/>"#
        )
        .unwrap();
    }

    fn dot(&mut self, x: f64, y: f64, r: f64, color: &str) {
        write!(self.0, r#"<circle cx="{x:.1}" cy="{y:.1}" r="{r}" fill="{color}" stroke="{BG}" stroke-width="2"/>"#).unwrap();
    }

    fn grid(&mut self, y: f64, value: &str) {
        self.line((53., y), (450., y), GRID, 1.);
        self.label(44., y + 5., "end", MUTED, value);
    }
}

fn path(points: impl Iterator<Item = (f64, f64)>) -> String {
    let mut d = String::from("M");
    for (x, y) in points {
        write!(d, "{x:.1} {y:.1} ").unwrap();
    }
    d
}

/// Arrival times in hours. Keep the same vertical scale across bandwidths.
pub fn arrivals(times: &Matrix, grid: &Matrix, density: &Vector, h: f64) -> Chart {
    let mut p = Plot::default();
    let x = |hour: f64| 53. + (hour - 6.) * 39.7;
    let y = |d: f64| 249. - 410. * d;
    for d in [0., 0.1, 0.2, 0.3, 0.4] {
        p.grid(y(d), &format!("{d:.1}"));
    }
    for hour in (6..=16).step_by(2) {
        p.label(
            x(hour as f64),
            288.,
            "middle",
            MUTED,
            &format!("{hour:02}:00"),
        );
    }
    let curve = path(grid.iter().zip(density).map(|(&t, &d)| (x(t), y(d))));
    write!(p.0, r##"<defs><linearGradient id="area-{h:.2}" x2="0" y2="1"><stop stop-color="{ORANGE}" stop-opacity=".44"/><stop offset="1" stop-color="{ORANGE}" stop-opacity=".03"/></linearGradient></defs><path d="{curve}V249H53Z" fill="url(#area-{h:.2})"/><path d="{curve}" fill="none" stroke="{ORANGE}" stroke-width="3.5" stroke-linejoin="round"/>"##).unwrap();
    for &t in times {
        p.line((x(t), 245.), (x(t), 260.), MINT, 3.);
    }
    let mut count = 0;
    for i in 1..density.len() - 1 {
        if density[i] > density[i - 1] && density[i] >= density[i + 1] {
            p.dot(x(grid[[i, 0]]), y(density[i]), 6.5, ORANGE);
            count += 1;
        }
    }
    let peaks = format!("{count} peak{}", if count == 1 { "" } else { "s" });
    p.label(22., 33., "start", MINT, &format!("Bandwidth {h:.2} h"));
    p.label(458., 33., "end", TEXT, &peaks);
    p.finish(format!(
        "Arrival density per hour. Bandwidth {h:.2} hours, {peaks}. Mint ticks mark arrivals."
    ))
}

/// Nearest-center connections and the corresponding sum of squared distances.
pub fn stops(sites: &Matrix, fits: &[Clusters], k: usize) -> Chart {
    let fit = &fits[k - 1];
    let colors = [ORANGE, MINT, "#aeb5ff", "#f7d688", "#ff99c5"];
    let mut p = Plot::default();
    let position = |m: &Matrix, i| (17. + 238. * m[[i, 0]], 286. - 238. * m[[i, 1]]);
    for i in 0..=5 {
        let v = 47.6 * i as f64;
        p.line((17. + v, 48.), (17. + v, 286.), GRID, 1.);
        p.line((17., 48. + v), (255., 48. + v), GRID, 1.);
    }
    p.label(
        20.,
        30.,
        "start",
        TEXT,
        &format!("{k} center{}", if k == 1 { "" } else { "s" }),
    );
    p.label(
        458.,
        30.,
        "end",
        MINT,
        &format!("Inertia {:.3}", fit.inertia),
    );
    for (i, &c) in fit.labels.iter().enumerate() {
        let (x, y) = position(sites, i);
        let color = colors[c % colors.len()];
        p.line((x, y), position(&fit.centers, c), color, 1.7);
        p.dot(x, y, 5.8, color);
    }
    for c in 0..k {
        let (x, y) = position(&fit.centers, c);
        let color = colors[c % colors.len()];
        write!(p.0, r#"<path d="M{x:.1} {y:.1}m-10 0 10-10 10 10-10 10Z" fill="{BG}" stroke="{color}" stroke-width="2.5"/>"#).unwrap();
        p.dot(x, y, 4., color);
    }
    p.label(280., 74., "start", MUTED, "k");
    p.label(310., 74., "start", MUTED, "Total d² (km²)");
    for (i, m) in fits.iter().enumerate() {
        let cy = 104. + i as f64 * 38.;
        let color = if k == i + 1 { MINT } else { "#60767e" };
        p.label(
            285.,
            cy + 5.,
            "middle",
            if k == i + 1 { MINT } else { MUTED },
            &(i + 1).to_string(),
        );
        p.line((310., cy), (459., cy), GRID, 12.);
        p.line(
            (310., cy),
            (310. + 149. * m.inertia / fits[0].inertia, cy),
            color,
            12.,
        );
    }
    p.finish(format!(
        "{} sites linked to {k} pickup center{}. Total squared distance {:.3} km².",
        sites.nrows(),
        if k == 1 { "" } else { "s" },
        fit.inertia
    ))
}

/// A moving cursor compares two shrunk estimates against the same city mean.
pub fn ratings(scores: &[[f64; 2]], mean: f64, prior: usize) -> Chart {
    let mut p = Plot::default();
    let x = |i: usize| 53. + i as f64 * 397. / (scores.len() - 1) as f64;
    let y = |v: f64| 236. - (v - 3.) * 81.;
    for stars in [3., 3.5, 4., 4.5, 5.] {
        p.grid(y(stars), &format!("{stars:.1}"));
    }
    for i in (0..scores.len()).step_by(5) {
        p.label(x(i), 268., "middle", MUTED, &i.to_string());
    }
    p.label(
        250.,
        294.,
        "middle",
        TEXT,
        &format!("Prior reviews: {prior}"),
    );
    let baseline = y(mean);
    write!(
        p.0,
        r#"<path d="M53 {baseline:.1}H450" stroke="{MUTED}" stroke-dasharray="4 6"/>"#
    )
    .unwrap();
    p.line((x(prior), 60.), (x(prior), 244.), MUTED, 1.4);
    for (i, (color, label)) in [(ORANGE, "1 review"), (MINT, "60 reviews")]
        .into_iter()
        .enumerate()
    {
        let d = path(scores.iter().enumerate().map(|(j, v)| (x(j), y(v[i]))));
        let cy = y(scores[prior][i]);
        write!(p.0,r#"<path d="{d}" fill="none" stroke="{color}" stroke-width="3.5" stroke-linejoin="round"/>"#).unwrap();
        p.dot(x(prior), cy, 7., color);
        let left = 23. + i as f64 * 225.;
        p.line((left, 29.), (left + 18., 29.), color, 4.);
        p.label(
            left + 28.,
            34.,
            "start",
            color,
            &format!("{label}  {:.2}", scores[prior][i]),
        );
    }
    let [one, many] = scores[prior];
    p.finish(format!("{prior} prior reviews. One review: {one:.2} stars. Sixty reviews: {many:.2} stars. City mean {mean:.2}."))
}

/// Two lines on the same six sensors. Keep the axes fixed as a reading moves.
pub fn omitted_reading(actual: &Vector, fitted: &Vector, omitted: &Vector, row: usize) -> Chart {
    let mut p = Plot::default();
    let x = |i: usize| 68. + 73. * i as f64;
    let y = |v: f64| 244. - 14. * v;
    for tick in [0., 4., 8., 12.] {
        p.grid(y(tick), &tick.to_string());
    }
    let focus = x(row);
    write!(
        p.0,
        r#"<path d="M{focus} 48V244" stroke="{MUTED}" stroke-dasharray="4 5"/>"#
    )
    .unwrap();
    for (i, (name, series, color)) in [("With", fitted, ORANGE), ("Without", omitted, MINT)]
        .into_iter()
        .enumerate()
    {
        let left = 20. + i as f64 * 218.;
        p.line((left, 26.), (left + 20., 26.), color, 3.5);
        p.label(
            left + 30.,
            31.,
            "start",
            color,
            &format!("{name} #{}: {:.2}", row + 1, series[row]),
        );
        let d = path(series.iter().enumerate().map(|(j, &v)| (x(j), y(v))));
        write!(
            p.0,
            r#"<path d="{d}" stroke="{color}" fill="none" stroke-width="3"/>"#
        )
        .unwrap();
        p.dot(focus, y(series[row]), 6., color);
    }
    for (i, &value) in actual.iter().enumerate() {
        p.dot(x(i), y(value), if i == row { 6.5 } else { 4.5 }, TEXT);
        p.label(x(i), 266., "middle", MUTED, &(i + 1).to_string());
    }
    p.label(
        249.,
        295.,
        "middle",
        TEXT,
        &format!("Sensor #{} reported {:.1}", row + 1, actual[row]),
    );
    p.finish(format!(
        "Sensor {} read {:.1}. Ridge predicts {:.2} with this reading and {:.2} without it.",
        row + 1,
        actual[row],
        fitted[row],
        omitted[row]
    ))
}

/// Show the five-sensor step-up example in rank order. Dot colors come
/// from the fitted support, not from comparing each dot with the line.
pub fn discoveries(fit: &Selected, alpha: f64) -> Chart {
    let mut order = [0, 1, 2, 3, 4];
    order.sort_by(|&i, &j| fit.pvalues[i].total_cmp(&fit.pvalues[j]));
    let mut p = Plot::default();
    let x = |rank: usize| 59. + 77. * rank as f64;
    let y = |v: f64| 240. - 1820. * v;
    for v in [0., 0.02, 0.04, 0.06, 0.08, 0.1] {
        p.grid(y(v), &format!("{v:.2}"));
    }
    p.label(15., 27., "start", ORANGE, &format!("α = {alpha:.2}"));
    p.label(222., 27., "middle", MUTED, "p-value");
    p.label(
        460.,
        27.,
        "end",
        MINT,
        &format!("{} of 5 kept", fit.indices.len()),
    );
    p.label(15., 267., "start", MUTED, "Rank");
    p.label(15., 291., "start", MUTED, "Sensor");
    p.line((x(0), y(0.)), (x(5), y(alpha)), ORANGE, 3.);
    for (i, &column) in order.iter().enumerate() {
        let rank = i + 1;
        let cx = x(rank);
        let cutoff = y((alpha / 5.) * rank as f64);
        p.line((cx - 6., cutoff), (cx + 6., cutoff), ORANGE, 3.);
        let value = fit.pvalues[column];
        let kept = fit.indices.contains(&column);
        let color = if kept { MINT } else { TEXT };
        p.dot(cx, y(value), if kept { 8. } else { 5. }, color);
        write!(p.0, r#"<text x="{cx}" y="{:.1}" text-anchor="middle" fill="{color}" stroke="{BG}" stroke-width="4" paint-order="stroke">{value:.3}</text>"#, y(value)-13.).unwrap();
        p.label(cx, 267., "middle", MUTED, &rank.to_string());
        p.label(cx, 291., "middle", color, &format!("S{}", column + 1));
    }
    let names = fit
        .indices
        .iter()
        .map(|j| format!("S{}", j + 1))
        .collect::<Vec<_>>();
    let kept = if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    };
    p.finish(format!(
        "At α = {alpha:.2}, {} of 5 sensors pass. Sensors kept: {kept}.",
        fit.indices.len()
    ))
}

/// Trace twice the two-row one-class objective. The marker comes from
/// the fitted coefficients, independently of the plotted quadratic.
pub fn pair_step(d: f64, gram: &Matrix, share: f64) -> Chart {
    let cost = |t: f64| {
        (1. - t).powi(2) * gram[[0, 0]]
            + 2. * t * (1. - t) * gram[[0, 1]]
            + t.powi(2) * gram[[1, 1]]
    };
    let mut p = Plot::default();
    let x = |t: f64| 55. + 394. * t;
    let y = |v: f64| 224. - 282. * (v - 0.4);
    p.label(16., 27., "start", TEXT, &format!("d = {d:.1}"));
    p.label(232., 27., "middle", ORANGE, "twice the cost");
    p.label(461., 27., "end", MINT, &format!("B: {:.1}%", 100. * share));
    for v in [0.4, 0.6, 0.8, 1.] {
        p.grid(y(v), &format!("{v:.1}"));
    }
    for t in [0., 0.25, 0.5, 0.75, 1.] {
        p.label(x(t), 248., "middle", MUTED, &format!("{t:.2}"));
    }
    let curve = path((0..=80).map(|i| {
        let t = i as f64 / 80.;
        (x(t), y(cost(t)))
    }));
    write!(
        p.0,
        r#"<path d="{curve}" fill="none" stroke="{ORANGE}" stroke-width="3"/>"#
    )
    .unwrap();
    let marker = (x(share), y(cost(share)));
    p.line(marker, (marker.0, y(0.4)), MINT, 1.5);
    p.dot(marker.0, marker.1, 7., MINT);
    p.label(x(0.), 282., "start", TEXT, "All A");
    p.label(x(0.5), 282., "middle", MINT, "Share moved to B");
    p.label(x(1.), 282., "end", TEXT, "All B");
    p.finish(format!(
        "At d = {d:.1}, the fitted share on B is {:.1}%. Twice the cost falls from {:.3} to {:.3}.",
        100. * share,
        cost(0.),
        cost(share)
    ))
}

/// Compare the first sensor in row-major and column-major fits. The masks
/// decide the labels, even when a printed value rounds to the cutoff.
pub fn variance_layout(fits: &[(usize, [VarianceMask; 2])], index: usize, cutoff: f64) -> Chart {
    let mut p = Plot::default();
    let (rows, masks) = &fits[index];
    let x = |n: usize| 56. + 391. * n as f64 / 100_000.;
    let y = |v: f64| 224. - (v - 0.2) * 560.;
    let at = x(*rows);
    p.label(15., 28., "start", TEXT, &format!("{}k rows", rows / 1000));
    for v in [0.2, 0.3, 0.4, 0.5] {
        p.grid(y(v), &format!("{v:.1}"));
    }
    for n in [0, 25_000, 50_000, 75_000, 100_000] {
        p.label(x(n), 247., "middle", MUTED, &format!("{}k", n / 1000));
    }
    let level = y(cutoff);
    write!(p.0, r#"<path d="M53 {level:.1}H450" stroke="{TEXT}" stroke-width="1.5" stroke-dasharray="5 5"/>"#).unwrap();
    p.label(56., level - 9., "start", TEXT, "cutoff");
    p.line((at, 47.), (at, 224.), MUTED, 1.);
    let [row, column] = masks.each_ref().map(|mask| mask.variances()[0]);
    let [a, b] = masks.each_ref().map(|mask| {
        if mask.indices().contains(&0) {
            "keep"
        } else {
            "drop"
        }
    });
    for (j, color) in [ORANGE, MINT].into_iter().enumerate() {
        let trace = |last: usize| {
            path(
                fits[..=last]
                    .iter()
                    .map(|(n, pair)| (x(*n), y(pair[j].variances()[0]))),
            )
        };
        for (end, opacity) in [(fits.len() - 1, 0.28), (index, 1.)] {
            write!(p.0, r#"<path d="{}" fill="none" stroke="{color}" opacity="{opacity}" stroke-width="3"/>"#, trace(end)).unwrap();
        }
        p.dot(at, y(masks[j].variances()[0]), 8. - j as f64 * 3., color);
    }
    p.label(220., 28., "middle", ORANGE, &format!("Row {row:.4}"));
    p.label(460., 28., "end", MINT, &format!("Column {column:.4}"));
    p.label(16., 284., "start", TEXT, "Sensor A");
    p.label(222., 284., "middle", ORANGE, &format!("Rows: {a}"));
    p.label(460., 284., "end", MINT, &format!("Columns: {b}"));
    p.finish(format!(
        "At {rows} rows and cutoff {cutoff}, row-major variance is {row:.6} ({a} A) and column-major variance is {column:.6} ({b} A)."
    ))
}

/// Compare the losses seen during an epoch with rescoring at its final bias.
pub fn batch_loss(trials: &[(f64, [f64; 2])], index: usize) -> Chart {
    let mut p = Plot::default();
    let (rate, [seen, final_loss]) = trials[index];
    let top = trials
        .iter()
        .flat_map(|(_, losses)| losses)
        .copied()
        .fold(1., f64::max)
        .ceil();
    let x = |r: f64| 54. + 390. * r;
    let y = |loss: f64| 218. - 160. * loss / top;
    p.label(22., 30., "start", TEXT, "Epoch 2  /  half squared error");
    p.label(459., 30., "end", TEXT, &format!("η {rate:.2}"));
    for i in 0..=5 {
        let v = i as f64 * top / 5.;
        p.grid(y(v), &format!("{v:.1}"));
        p.label(
            x(i as f64 / 5.),
            241.,
            "middle",
            MUTED,
            &format!("{:.1}", i as f64 / 5.),
        );
    }
    p.label(250., 264., "middle", MUTED, "Learning rate η");
    p.line((x(rate), 50.), (x(rate), 218.), TEXT, 1.);
    for (j, color) in [ORANGE, MINT].into_iter().enumerate() {
        let trace = path(trials.iter().map(|(r, losses)| (x(*r), y(losses[j]))));
        write!(p.0, r#"<path d="{trace}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>"#).unwrap();
        p.dot(x(rate), y(trials[index].1[j]), 8. - j as f64 * 2., color);
    }
    p.label(
        20.,
        292.,
        "start",
        ORANGE,
        &format!("During fit  {seen:.3}"),
    );
    p.label(
        458.,
        292.,
        "end",
        MINT,
        &format!("Rescored  {final_loss:.3}"),
    );
    p.finish(format!(
        "Learning rate {rate:.2}. Epoch two recorded {seen:.3} during fitting. Rescoring the same rows after the last update gives {final_loss:.3}."
    ))
}

/// Mean validation R² for three widths. The dashed shortcut skips the
/// middle candidate; both winners come from fitted selectors.
pub fn rfecv_step(d: f64, fine: &FeatureSelection, coarse: &FeatureSelection) -> Chart {
    let mut p = Plot::default();
    let x = |i: usize| 96. + i as f64 * 159.;
    let y = |v: f64| 224. - 153. * v;
    let points = [0, 1, 2].map(|i| (x(i), y(fine.cv_scores[i])));
    p.label(18., 29., "start", TEXT, "Mean validation R²");
    p.label(462., 29., "end", TEXT, &format!("Reversal d = {d:.1}"));
    for i in 0..=4 {
        let score = i as f64 / 4.;
        p.grid(y(score), &format!("{score:.2}"));
    }
    for i in 0..2 {
        p.line(points[i], points[i + 1], MINT, 2.5);
    }
    write!(p.0, r#"<path d="M{} {:.1}L{} {:.1}" stroke="{ORANGE}" stroke-width="3" stroke-dasharray="7 5"/>"#,
           x(0), points[0].1, x(2), points[2].1).unwrap();
    for (i, (u, v)) in points.into_iter().enumerate() {
        let width = i + 1;
        if coarse.indices.len() == width {
            p.dot(u, v, 12., ORANGE);
        }
        p.dot(
            u,
            v,
            7.,
            if fine.indices.len() == width {
                MINT
            } else {
                TEXT
            },
        );
        p.label(
            u,
            v - 17.,
            "middle",
            TEXT,
            &format!("{:.3}", fine.cv_scores[i]),
        );
        p.label(u, 248., "middle", MUTED, ["A", "A + B", "A + B + C"][i]);
    }
    let (a, b) = (fine.indices.len(), coarse.indices.len());
    p.label(18., 287., "start", MINT, &format!("Step 1 → keep {a}"));
    p.label(462., 287., "end", ORANGE, &format!("Step 2 → keep {b}"));
    p.finish(format!(
        "At d = {d:.1}, validation R² for one, two and three sensors is {:.3}, {:.3} and {:.3}. Step one keeps {a}. Step two skips the middle width and keeps {b}.",
        fine.cv_scores[0], fine.cv_scores[1], fine.cv_scores[2]
    ))
}

/// The two count axes share a scale: the segment to the reconstructed
/// blank note should meet the principal line at a right angle.
pub fn blank_note(extra: usize, fit: &Projection, score: f64, rebuilt: &Vector) -> Chart {
    let mut p = Plot::default();
    let point = |x: f64, y: f64| (45. + 51. * x, 218. - 51. * y);
    let mean = fit.mean();
    let axis = fit.components().row(0);
    let line = |x| point(x, mean[1] + (x - mean[0]) * axis[1] / axis[0]);
    let pair = |v: &Vector| format!("({:.2}, {:.2})", v[0], v[1]);
    p.label(18., 29., "start", TEXT, "Word counts");
    p.label(462., 29., "end", TEXT, &format!("Blank notes: {extra}"));
    for j in 0..=4 {
        let x = j as f64;
        p.line(point(x, 0.), point(x, 3.), GRID, 1.);
        p.label(point(x, 0.).0, 272., "middle", MUTED, &j.to_string());
    }
    for j in 0..=3 {
        let y = j as f64;
        p.line(point(0., y), point(4., y), GRID, 1.);
        p.label(28., point(0., y).1 + 5., "end", MUTED, &j.to_string());
    }
    p.label(147., 295., "middle", MUTED, "sun →");
    p.label(63., 64., "start", MUTED, "↑ rain");
    p.line(line(0.), line(4.), ORANGE, 2.5);
    let (a, b) = point(rebuilt[0], rebuilt[1]);
    p.line(point(0., 0.), (a, b), MINT, 2.);
    for (x, y) in [point(4., 0.), point(0., 3.), point(0., 0.)] {
        p.dot(x, y, 5., TEXT);
    }
    let (x, y) = point(mean[0], mean[1]);
    p.dot(x, y, 6., ORANGE);
    p.dot(a, b, 6., MINT);
    let error = rebuilt.dot(rebuilt).sqrt();
    for (i, (name, value, color)) in [
        ("Training mean", pair(mean), ORANGE),
        ("Blank score", format!("{score:.3}"), TEXT),
        ("Rebuilt note", pair(rebuilt), MINT),
        ("Error length", format!("{error:.3}"), MINT),
    ]
    .into_iter()
    .enumerate()
    {
        let y = 73. + 61. * i as f64;
        p.label(300., y, "start", MUTED, name);
        p.label(300., y + 21., "start", color, &value);
    }
    p.finish(format!(
        "With {extra} blank notes in training, the mean is {}. A new blank note scores {score:.3} and projects to {}, a distance of {error:.3}.",
        pair(mean), pair(rebuilt)
    ))
}

/// A section through the Gaussian process surface, in units of the RBF
/// length scale. Shading is uncertainty in the signal, excluding new noise.
pub fn repeat_sensor(n: usize, grid: &Matrix, mean: &Vector, std: &Vector) -> Chart {
    let mut p = Plot::default();
    let mid = grid.nrows() / 2;
    let x = |t: f64| 251.5 + 99.25 * t;
    let y = |v: f64| 166. - 74. * v;
    for v in [-1., 0., 1.] {
        p.grid(y(v), &format!("{v:.0}"));
    }
    for t in -2..=2 {
        p.label(x(t as f64), 264., "middle", MUTED, &t.to_string());
    }
    let point = |i: usize, side: f64| (x(grid[[i, 0]]), y(mean[i] + side * std[i]));
    let band = path(
        (0..mean.len())
            .map(|i| point(i, 1.))
            .chain((0..mean.len()).rev().map(|i| point(i, -1.))),
    );
    let curve = path((0..mean.len()).map(|i| point(i, 0.)));
    write!(p.0, r#"<path d="{band}Z" fill="{MINT}" fill-opacity=".15" stroke="{MINT}" stroke-width="1.5"/><path d="{curve}" fill="none" stroke="{ORANGE}" stroke-width="3"/>"#).unwrap();
    p.line(point(mid, -1.), point(mid, 1.), MINT, 2.);
    p.dot(x(0.), y(1.), 5., TEXT);
    p.dot(x(0.), y(mean[mid]), 5., ORANGE);
    p.label(20., 28., "start", TEXT, &format!("Readings: {n}"));
    p.label(
        460.,
        28.,
        "end",
        MINT,
        &format!("At 0: {:.3} ± {:.3}", mean[mid], std[mid]),
    );
    p.label(53., 293., "start", ORANGE, "Mean");
    p.label(251.5, 293., "middle", MUTED, "Position");
    p.label(450., 293., "end", MINT, "±1 std");
    p.finish(format!(
        "{n} readings at position zero. Estimated signal {:.3}, standard deviation {:.3}. Two units away the standard deviation is {:.3}.",
        mean[mid], std[mid], std[0]
    ))
}

/// Compare hard votes [0, 1] and [0, 2] with the first weight fixed at −1.
/// Unlike a zero score, a class beyond the last vote is absent from the tally.
pub fn signed_votes(tree_weight: f64, winners: [usize; 2]) -> Chart {
    let mut p = Plot::default();
    let labels = [7, 12, 41];
    p.label(
        18.,
        27.,
        "start",
        TEXT,
        &format!("Tree weight {tree_weight:+.2}"),
    );
    p.label(462., 27., "end", MINT, "Mint = winner");
    p.line((240., 46.), (240., 291.), GRID, 1.);
    for (row, winner) in winners.into_iter().enumerate() {
        let left = 240. * row as f64;
        let last = row + 1;
        p.label(
            left + 120.,
            59.,
            "middle",
            TEXT,
            &format!("Votes: 7 and {}", labels[last]),
        );
        p.line((left + 14., 157.), (left + 226., 157.), MUTED, 1.);
        for (k, label) in labels.iter().enumerate() {
            let x = left + 48. + 72. * k as f64;
            let color = if k == winner { MINT } else { ORANGE };
            if k > last {
                p.label(x, 146., "middle", MUTED, "out");
                p.label(x, 267., "middle", MUTED, &label.to_string());
                continue;
            }
            let score = if k == 0 {
                -1.
            } else if k == last {
                tree_weight
            } else {
                0.
            };
            let y = 157. - 34. * score;
            p.line((x, 157.), (x, y), color, 5.);
            p.dot(x, y, 6., color);
            p.label(
                x,
                y + if score < 0. { 22. } else { -12. },
                "middle",
                color,
                &format!("{score:.2}"),
            );
            p.label(x, 267., "middle", color, &label.to_string());
            if k == winner {
                p.label(x, 290., "middle", MINT, "wins");
            }
        }
    }
    p.finish(format!(
        "Weight on 7 is −1. With tree weight {tree_weight:+.2}, votes for 7 and 12 select {}. Votes for 7 and 41 select {}. Only the second tally includes 12 at zero without a vote.",
        labels[winners[0]], labels[winners[1]]
    ))
}

/// One candidate cut. The hollow marker is counted but has zero weight.
pub fn fourth_row(rows: &Matrix, cut: f64, predictions: &Vector, leaves: usize) -> Chart {
    let mut p = Plot::default();
    let x = |v: f64| 66. + v * 370.;
    let y = |v: f64| 237. - v * 13.;
    let position = rows[[3, 0]];
    let left = rows.column(0).iter().filter(|&&v| v <= cut).count();
    let right = rows.nrows() - left;
    let status = if leaves == 1 { "No split" } else { "Split" };
    p.label(
        18.,
        26.,
        "start",
        TEXT,
        &format!("Fourth row at {position:.2}"),
    );
    p.label(462., 26., "end", MINT, status);
    p.label(142., 56., "middle", TEXT, &format!("Left: {left}"));
    p.label(360., 56., "middle", TEXT, &format!("Right: {right}"));
    p.line((x(0.), 83.), (x(1.), 83.), GRID, 2.);
    p.line((x(cut), 47.), (x(cut), 246.), MUTED, 1.);
    for row in 0..3 {
        let level = [76., 90., 83.][row];
        p.dot(x(rows[[row, 0]]), level, 6., ORANGE);
    }
    // A ring leaves the filled markers visible at coincident positions.
    write!(
        p.0,
        r#"<circle cx="{:.1}" cy="83" r="14" fill="none" stroke="{ORANGE}" stroke-width="2"/>"#,
        x(position)
    )
    .unwrap();
    for value in [0., 3., 9.] {
        p.grid(y(value), &format!("{value}"));
    }
    let (a, b) = (predictions[0], predictions[1]);
    p.line((x(0.), y(a)), (x(cut), y(a)), MINT, 4.);
    p.line((x(cut), y(b)), (x(1.), y(b)), MINT, 4.);
    p.dot(x(cut), y(a), 6., MINT);
    for value in [0., cut, 1.] {
        p.label(x(value), 263., "middle", MUTED, &format!("{value}"));
    }
    p.label(18., 293., "start", ORANGE, "Ring: weight 0");
    p.label(
        462.,
        293.,
        "end",
        MINT,
        &format!("Predictions: {a} and {b}"),
    );
    p.finish(format!(
        "Zero-weight row at {position:.2}. The cut at {cut} puts {left} rows on the left and {right} on the right. {status}. Predictions at 0 and 1: {a} and {b}."
    ))
}

/// Each point holds the cutoff, the continued forecast and the replayed one.
pub fn rain_rule(points: &[[f64; 3]], active: usize, signal: f64) -> Chart {
    let mut p = Plot::default();
    let x = |cut: f64| 66. + 148. * cut;
    let y = |prob: f64| 225. - 160. * prob;
    let [cut, kept, replay] = points[active];
    p.label(18., 29., "start", TEXT, &format!("Rain at signal {signal}"));
    p.label(462., 29., "end", MINT, &format!("Cutoff {cut:.1}"));
    for pct in [0, 25, 50, 75, 100] {
        p.grid(y(pct as f64 / 100.), &format!("{pct}%"));
    }
    for v in [0., 0.5, 1., 1.5, 2., 2.5] {
        p.label(x(v), 248., "middle", MUTED, &format!("{v:.1}"));
    }
    p.line((x(cut), 50.), (x(cut), 228.), TEXT, 1.);
    // Draw the wider replay curve first so it remains visible on ties.
    for (j, color, width) in [(2, ORANGE, 7.), (1, MINT, 3.)] {
        let mut d = format!("M{:.1} {:.1}", x(points[0][0]), y(points[0][j]));
        for pair in points.windows(2) {
            if pair[0][j] != pair[1][j] {
                write!(d, "H{:.1}V{:.1}", x(pair[1][0]), y(pair[1][j])).unwrap();
            }
        }
        write!(d, "H{:.1}", x(points[points.len() - 1][0])).unwrap();
        write!(
            p.0,
            r#"<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"/>"#
        )
        .unwrap();
        p.dot(x(cut), y(points[active][j]), width + 3., color);
    }
    let keep = format!("Keep counts: {:.1}%", kept * 100.);
    let redo = format!("Replay: {:.1}%", replay * 100.);
    p.label(18., 286., "start", MINT, &keep);
    p.label(462., 286., "end", ORANGE, &redo);
    p.finish(format!(
        "Rain probability for signal {signal} at cutoff {cut:.1}. {keep}. {redo}."
    ))
}
