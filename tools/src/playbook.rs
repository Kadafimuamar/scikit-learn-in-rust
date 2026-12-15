use super::{chrome::Browser, notebooks::BOOKS, site};
use anyhow::{Context, Result, ensure};
use image::imageops::FilterType;
use serde_json::{Value, json};
use std::fs;

fn gallery(browser: &mut Browser) -> Result<Vec<String>> {
    ensure!(
        browser.eval("return el('modelLab').open && !el('mesh').hidden")? == true,
        "expected a WebGL 2 canvas in the open gallery"
    );
    Ok(serde_json::from_value(browser.eval(
        "return Array.from(el('modelSelect').options,o=>o.value)",
    )?)?)
}

fn select(browser: &mut Browser, id: &str) -> Result<()> {
    let value = browser.eval(&format!(
        "const menu=el('modelSelect');menu.value={};
        menu.dispatchEvent(new Event('change'));await frame();return location.hash",
        json!(id)
    ))?;
    ensure!(value == format!("#models/{id}"), "could not select {id}");
    Ok(())
}

pub fn figures(ids: &[&str], write: bool) -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1320, 900, 1.)?;
    browser.open(&format!("{url}#models"))?;
    let all = gallery(&mut browser)?;
    for id in ids {
        ensure!(all.iter().any(|k| k == id), "unknown figure {id}");
    }
    fs::create_dir_all("target/figures")?;
    for id in all
        .iter()
        .filter(|id| ids.is_empty() || ids.contains(&id.as_str()))
    {
        ensure!(
            id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid model ID"
        );
        select(&mut browser, id)?;
        let png = browser
            .download_png()
            .with_context(|| format!("exporting {id}"))?;
        let image = image::load_from_memory(&png)?;
        ensure!(
            (image.width(), image.height()) == (1440, 1244),
            "wrong PNG dimensions"
        );
        fs::write(format!("target/figures/{id}.png"), png)?;
        let poster =
            image
                .crop_imm(0, 128, 1440, 976)
                .resize_exact(1080, 732, FilterType::Lanczos3);
        let dest = format!("target/figures/{id}.webp");
        poster.to_rgb8().save(&dest)?;
        if write {
            fs::copy(&dest, format!("docs/figures/{id}.webp"))?;
        }
        println!("Exported {id} in target/figures");
    }
    Ok(())
}

pub fn cover(write: bool) -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1280, 540, 1.5)?;
    browser.open(&url)?;
    browser.eval(r#"
        const style=document.createElement('style');
        style.textContent=`
            html,body {overflow:hidden}
            header,.actions .textlink,.strip,section,footer,aside,.model-tools,figcaption button {display:none}
            .hero {height:540px; padding:0; width:89%}
            .intro p {max-width:520px; font:16px Plex; margin:28px 0; color:#c1cbcf}
            .intro .button {background:var(--mint); color:#101417; font-size:18px}
            .eyebrow {margin-bottom:30px; font-size:14px; letter-spacing:2px}
            h1 {font-size:102px}
            figcaption {font-size:12px}
            body {background:radial-gradient(ellipse at 87% 45%,#1e2327,#101417 65%)}`;
        document.head.append(style);
        document.querySelector('.intro p').textContent='3D models  /  Rust notebooks  /  Hands-on labs';
        document.querySelector('.eyebrow').lastChild.textContent='Experimental machine learning playbook';
        const link=document.querySelector('.intro .button');
        link.firstChild.textContent='Start learning on GitHub Pages';
        link.querySelector('span').textContent='↗';
        await document.fonts.ready;await frame();await frame();
    "#)?;
    let png = browser.screenshot()?;
    let cover = image::load_from_memory(&png)?;
    ensure!(
        (cover.width(), cover.height()) == (1920, 810),
        "wrong banner dimensions"
    );
    fs::create_dir_all("target/figures")?;
    fs::write("target/figures/banner.png", &png)?;
    if write {
        fs::write("docs/banner.png", png)?;
    }
    println!("Rendered target/figures/banner.png");
    Ok(())
}

fn check_viewer(browser: &mut Browser, width: u32) -> Result<()> {
    browser.resize(width, 850, 1.)?;
    browser.eval("el('modelsLink').click(); await frame()")?;
    let models = gallery(browser)?;
    select(browser, "kde")?;
    let before = browser.screenshot()?;
    browser.eval(
        "el('mesh').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));await frame()",
    )?;
    ensure!(
        before != browser.screenshot()?,
        "rotation did not change the mesh"
    );
    ensure!(
        browser
            .eval("el('resetView').click(); return el('modelResult').value.includes('2 modes')")?
            == true,
        "unexpected KDE peak count"
    );
    ensure!(browser.eval("el('modelValue').value=.36; el('modelValue').oninput();return el('modelResult').value.includes('1 mode ·')")?==true,
        "changing the bandwidth failed");
    if width > 820 {
        browser.download_png()?;
        let playback = browser.eval("
            const button=el('playModel'), slider=el('modelValue');
            button.click();
            const start=slider.value;
            const limit=performance.now()+4500;
            while(slider.value===start && performance.now()<limit) await frame();
            button.click();
            const paused=button.textContent==='Resume' && slider.valueAsNumber>Number(start);
            button.click();
            slider.value=.35; slider.dispatchEvent(new Event('input'));
            if (button.classList.contains('playing')) throw Error('scrub did not pause');
            button.click();
            while(button.classList.contains('playing') && performance.now()<limit) await frame();
            return [start,paused,slider.value,button.textContent,el('modelResult').value.includes('1 mode ·')];
        ")?;
        ensure!(
            playback == json!(["0.07", true, "0.36", "Replay", true]),
            "3D playback failed: {playback}"
        );
    }
    for id in &models {
        select(browser, id)?;
        ensure!(browser.eval("const d=el('modelLab');return d.scrollWidth<=d.clientWidth && !!el('modelResult').value")?==true,
            "missing readout or overflow for {id} at {width}px");
    }
    let selected = browser.eval(
        "el('modelLesson').click();await frame();
        const id=document.querySelector('.lessons [aria-pressed=true]').dataset.model;
        el('lessonModel').click();await frame();return [id,el('modelSelect').value]",
    )?;
    ensure!(
        selected == json!([models.last(), models.last()]),
        "round trip to lesson failed"
    );
    browser.call(
        "Input.dispatchKeyEvent",
        json!({"type":"keyDown","key":"Escape","windowsVirtualKeyCode":27}),
    )?;
    ensure!(
        browser.eval(
            "await frame();await frame();return !!document.querySelector('#modelHome #mesh')"
        )? == true,
        "Escape failed to close gallery"
    );
    Ok(())
}

fn check_motion(browser: &mut Browser) -> Result<()> {
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        browser.eval("window.scrollTo(0,0);await frame();await frame()")?;
        let start = browser.eval(
            "
            el('playPreview').click();await frame();await frame();
            const playing=el('modelLab').open && el('playModel').textContent==='Pause';
            el('closeModels').click();await frame();await frame();
            return playing && !el('playModel').classList.contains('playing');
        ",
        )?;
        ensure!(start == true, "home playback failed at {width}px");
        let ridge = browser.eval(
            "
            el('lab').scrollIntoView();await frame();
            const button=document.querySelector('#lab .play');
            el('alpha').value=80;el('alpha').dispatchEvent(new Event('input'));
            button.click();
            const atZero=el('equation').value;
            const path=el('errors').getAttribute('d');
            el('alpha').value=60;el('alpha').dispatchEvent(new Event('input'));
            return atZero.endsWith('RMSE 1.13') && path!==el('errors').getAttribute('d')
                && !button.classList.contains('playing');
        ",
        )?;
        ensure!(ridge == true, "ridge residuals failed");
        for (id, _) in BOOKS {
            let probe=format!("const id={};",json!(id)) + "
                const card=el('book-'+id), img=card.querySelector('img');
                card.scrollIntoView({block:'center'});await frame();
                const end=performance.now()+5000;
                while(!card.querySelector('.play') && performance.now()<end) await frame();
                await img.decode();
                const control=card.querySelector('.play'), input=card.querySelector('input');
                const {frames}=await (await fetch('notebooks/'+id+'.json')).json();
                control.click();
                if (input.value!=='0' || control.textContent!=='Pause') throw Error('play '+id);
                for (let i=0;i<frames.length;i++) {
                    input.value=i;input.dispatchEvent(new Event('input'));
                    await img.decode();
                    if(img.alt!==frames[i][0] || await (await fetch(img.src)).text()!==frames[i][1])
                        throw Error('wrong frame '+id+' '+i);
                }
                if(control.textContent!=='Replay' || card.scrollWidth>card.clientWidth) throw Error('chart '+id);
                card.querySelector('[data-lab]').click();await frame();
                const selected=el('modelSelect').value;
                if(el('modelBook').hidden || el('modelBook').href!==card.querySelector('a').href)
                    throw Error('missing return link for '+id);
                el('closeModels').click();await frame();await frame();
                return [selected,card.querySelector('a').getAttribute('href')];
            ";
            let result = browser.eval(&probe)?;
            ensure!(
                result == json!([id, format!("notebooks/{id}.html")]),
                "wrong notebook links: {result}"
            );
        }
    }
    Ok(())
}

fn check_benchmarks(browser: &mut Browser, url: &str) -> Result<()> {
    let link = browser.eval(
        "const menu=el('workload');
         menu.value='digits';menu.dispatchEvent(new Event('change'));
         if (el('comparison').hidden || menu.length!==7 || el('pairedRows').rows.length!==4 ||
             !el('pairedInfo').textContent.includes('Accuracy')) throw Error('home comparison');
         return el('compareLink').href",
    )?;
    ensure!(
        link == format!("{url}benchmarks/#digits"),
        "benchmark link: {link}"
    );
    browser.open(link.as_str().unwrap())?;
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        let ok = browser.eval(
            "const end=performance.now()+5000;
             while(!el('pairs').children.length && performance.now()<end) await frame();
             const select=el('experiment'), menu=el('metrics');
             if (select.value!=='digits' || !el('agreement').textContent.startsWith('Label agreement') ||
                 menu.children.length!==7) throw Error('benchmark deep link');
             const {experiments}=await (await fetch('report.json')).json();
             for (const button of menu.children) {
                 button.click();
                 if (el('measure').textContent!==button.textContent ||
                     el('pairs').children.length!==experiments.length ||
                     document.querySelectorAll('.track i').length!==2*experiments.length)
                     throw Error('benchmark chart '+button.textContent);
             }
             el('spread').open=true;
             for (const [i,c] of experiments.entries()) {
                 el('pairs').children[i].click();
                 const rows=el('performance').rows;
                 if (select.value!==c.case || rows[0].cells[1].textContent!==c.rust.fit.median_ms.toFixed(4) ||
                     rows[6].cells[2].textContent!==c.python.inference.peak_mib.toFixed(2) ||
                     el('quality').rows.length!==c.scores.length || document.documentElement.scrollWidth>innerWidth)
                     throw Error('benchmark readout or overflow: '+c.case);
             }
             select.value='digits';select.dispatchEvent(new Event('change'));
             return el('quality').textContent.includes('Macro F1')",
        )?;
        ensure!(ok == true, "benchmark selector failed at {width}px");
    }
    for file in ["report.csv", "report.json"] {
        let bytes = browser.download(&format!(
            "document.querySelector('a[href=\"{file}\"]').click()"
        ))?;
        ensure!(
            bytes == fs::read(format!("docs/benchmarks/{file}"))?,
            "wrong benchmark download: {file}"
        );
    }
    Ok(())
}

fn check_evidence(browser: &mut Browser, url: &str) -> Result<()> {
    browser.open(&format!("{url}reliability/"))?;
    let links = browser.eval(r#"
        const end = performance.now() + 5000;
        while(!el('cards').children.length && performance.now()<end) await frame();
        if(el('total').textContent !== '207' || el('cards').children.length !== 207)
            throw Error('missing evidence inventory: '+el('matches').textContent);
        const paths = new Set(Array.from(document.links, link => link.href));
        for (const path of paths) {
            const u = new URL(path);
            if (u.origin === location.origin) {
                if (!(await fetch(u, {method:'HEAD'})).ok) throw Error('missing '+path);
            } else if (!path.startsWith('https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/')) {
                throw Error('unexpected evidence link '+path);
            }
        }
        return paths.size;
    "#)?;
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        let ok = browser.eval(r#"
            const filter = (id, value) => {el(id).value=value; el(id).dispatchEvent(new Event('input'))};
            filter('module',''); filter('status',''); filter('search','MNIST');
            const cards=el('cards');
            if(cards.children.length!==3) throw Error('dataset filter');
            filter('status','passed'); filter('module','neural_network');
            if(cards.children.length!==1 || !cards.textContent.includes('MLPClassifier'))
                throw Error('combined filters');
            for(const detail of cards.querySelectorAll('details')) detail.open=true;
            await frame();
            const table = cards.querySelector('table.quality');
            if(!table?.caption || !table.querySelector('th[scope=row]') || !table.textContent.includes('Macro F1'))
                throw Error('missing quality table or score');
            if(!cards.textContent.includes('Peak MiB') || !cards.textContent.includes('Extra MiB'))
                throw Error('missing phase-specific memory');
            if(!cards.textContent.includes('cargo xtask benchmark mnist-mlp') ||
               !cards.querySelector('a[href="runs/mnist-mlp.json"]'))
                throw Error('missing benchmark command or raw report');
            if(document.documentElement.scrollWidth>innerWidth) {
                const outside = [...document.querySelectorAll('body *')].filter(node =>
                    !node.closest('.table-wrap') && node.getBoundingClientRect().right>innerWidth);
                throw Error(`evidence overflow at ${innerWidth}px: ${outside.slice(0,5).map(node=>node.outerHTML.slice(0,90))}`);
            }
            filter('module','');filter('status','');filter('search','higgs');
            if(cards.querySelectorAll('a[href^="runs/higgs"]').length!==6 || cards.textContent.includes('SUSY'))
                throw Error('scaling series filter');
            filter('search','KNeighborsClassifier');
            return cards.textContent.includes('panel_distance') && cards.querySelector('a[href^="https://github.com/"]').href.includes('/blob/main/');
        "#)?;
        ensure!(ok == true, "estimator evidence check failed at {width}px");
    }
    println!("Checked {links} evidence links and desktop/mobile filters");
    Ok(())
}

/// Check the requests made by the lesson before the independent checks below
/// fetch their own copies. Fail one optional request, then retry with another
/// feed selected while the response is deliberately held back.
fn open_studies(browser: &mut Browser, url: &str, width: u32) -> Result<()> {
    browser.resize(width, 900, 1.)?;
    browser.open(&format!("{url}streams/?viewport={width}"))?;
    let sizes = browser.eval(r#"
        const until = async (check, label) => {
            const end = performance.now() + 10000;
            while(!check() && performance.now() < end) await frame();
            if(!check()) throw Error(label);
        };
        await until(()=>document.body.dataset.ready==='true','core replay');
        const status = el('status').textContent;
        if(!status.includes('restarted after minute 583') || !status.includes('19 scheduled polls skipped'))
            throw Error('missing field recording interruption: '+status);
        const fetched = () => performance.getEntriesByType('resource').filter(r=>r.initiatorType==='fetch');
        const initial = fetched();
        const core = ['capture/manifest.json','capture/report.json','timeline.json'];
        if(initial.length !== core.length || !core.every(file=>initial.some(r=>r.name.endsWith('/streams/'+file))) ||
           el('target').disabled || el('scores').rows.length !== 3 || !el('trace').querySelector('path'))
            throw Error('unexpected first replay requests: '+initial.map(r=>r.name));
        el('try-forecast').click();
        el('practice-repeat').click();
        await frame();
        if(!el('practice').open || el('practice-scores').rows.length!==3 || fetched().length!==3)
            throw Error('practice should use the three core files');
        el('practice-close').click();
        const original = window.fetch;
        let attempts = 0, resume, recent;
        window.fetch = async (path, ...args) => {
            if(path === 'recent.json') {
                if(++attempts === 1) return new Response('',{status:503});
                await new Promise(resolve=>{ resume = resolve; });
                const response = await original(path, ...args);
                recent = response.clone().json();
                return response;
            }
            return original(path, ...args);
        };
        const panel = el('recent-panel');
        location.hash = panel.id;
        await until(()=>panel.dataset.study==='error','deep link and local error');
        const retry = panel.querySelector('[role=status] button');
        el('target').value=2;
        el('target').dispatchEvent(new Event('input'));
        if(!retry || !panel.open || !el('position').textContent.startsWith('2 /') ||
           document.body.dataset.ready !== 'true') throw Error('optional failure stopped playback');
        retry.click();
        await until(()=>resume,'retry started');
        const selectFeed = f => {
            el('feed').value=f;
            el('feed').dispatchEvent(new Event('change'));
        };
        selectFeed('weather');
        if(!panel.hidden) throw Error('exposed transport history for weather');
        selectFeed('bikes');
        resume();
        const ready = node => node.dataset.study === 'ready';
        await until(()=>ready(panel),'pending feed change');
        const bikes = (await recent).feeds.bikes;
        if(panel.hidden || +el('recent-index').max !== bikes.forecasts.length ||
           !el('recent-scope').textContent.includes(`${bikes.later.scored} of ${bikes.later.issued}`))
            throw Error('stale answer after retry');
        panel.open=false;
        await frame();
        panel.open=true;
        await frame();
        selectFeed('traffic');
        if(attempts!==2) throw Error('successful study fetched again');
        window.fetch = original;
        location.hash = 'match-panel';
        await until(()=>el('match-panel').open && ready(el('load-pairs')), 'nested link to paired windows');
        const panels = [...document.querySelectorAll('[data-study]')];
        for(const node of panels.filter(p=>p.tagName==='DETAILS')) node.open=true;
        for(const node of panels.filter(p=>p.tagName!=='DETAILS')) {
            node.scrollIntoView({behavior:'instant'});
            await until(()=>ready(node),node.id);
        }
        await until(()=>panels.every(ready),'load all studies');
        const once = file=>fetched().filter(r=>r.name.endsWith('/streams/'+file)).length===1;
        if(!['holdout.json','paced/windows.jsonl','optimized/windows.jsonl'].every(once))
            throw Error('repeated shared study fetch');
        window.scrollTo({top:0,behavior:'instant'});
        return [initial.length, initial.reduce((total,r)=>total+r.decodedBodySize,0), panels.length];
    "#)?;
    println!(
        "First replay at {width}px: {} data requests · {} decoded bytes · {} optional studies checked",
        sizes[0], sizes[1], sizes[2]
    );
    Ok(())
}

fn check_streams(browser: &mut Browser, url: &str, files: &str) -> Result<()> {
    browser.open(&format!("{url}streaming-lesson.html"))?;
    ensure!(
        browser.eval("return document.querySelector('a[href=\"streams/\"]').href")?
            == format!("{url}streams/"),
        "missing link from offline exercise to replay"
    );
    for width in [1280, 390, 320] {
        open_studies(browser, url, width)?;
        let ok = browser.eval(r#"
            if(!document.querySelector('a[href="../streaming-lesson.html"]'))
                throw Error('missing exercise link');
            const select = (id, value) => {
                el(id).value = value;
                el(id).dispatchEvent(new Event('change'));
            };
            const move = (id, n) => {
                el(id).value = n;
                el(id).dispatchEvent(new Event('input'));
            };
            const checkPlot = (id, count, single = false) => {
                const paths = el(id).querySelectorAll('path');
                if(paths.length !== count || [...paths].some(p =>
                    (!single && !p.getTotalLength()) || /NaN|Infinity/.test(p.getAttribute('d'))) ||
                    (single && el(id).querySelectorAll('circle').length < count))
                    throw Error('invalid plot '+id);
            };
            const json = async path => (await fetch(path)).json();
            const data = await json('timeline.json');
            const sensitivity = await json('sensitivity.json');
            const holdout = await json('holdout.json');
            const traffic = await json('traffic.json');
            const horizon = await json('horizon.json');
            const bands = await json('intervals.json');
            const endpoints = await json('endpoints.json');
            const changes = await json('changes.json');
            const recent = await json('recent.json');
            const gaussian = await json('gaussian.json');
            const blend = await json('blend.json');
            for (const feed of ['weather','traffic','bikes']) {
                select('feed', feed);
                el('sensitivity-panel').open = true;
                const omissions = sensitivity.feeds[feed];
                if (+el('sensitivity-index').max !== omissions.blocks.length)
                    throw Error('missing half hours '+feed);
                for (const key of ['online','frozen']) {
                    select('sensitivity-method',key);
                    let best = -1, max = -1;
                    for(const [index,block] of omissions.blocks.entries()) {
                        move('sensitivity-index',index+1);
                        const table = el('sensitivity-scores').rows;
                        const keep = data[feed].filter(p=>p.issue_minute<block.from_minute || p.issue_minute>=block.until_minute);
                        const read = table[2].cells[key==='online'?2:3].textContent;
                        const omitted = data[feed].length-keep.length;
                        if(+table[1].cells[1].textContent!==omitted || +table[2].cells[1].textContent!==keep.length ||
                           el('sensitivity-position').value!==`Min ${block.from_minute}–${block.until_minute-1}` ||
                           document.documentElement.scrollWidth>innerWidth)
                            throw Error('wrong omission, count or layout '+feed+' '+index);
                        if(!keep.length) {
                            if(read!=='—') throw Error('empty remainder received a score');
                            continue;
                        }
                        const score = keep.reduce((sum,p)=>sum+Math.abs(p[key]-p.observed)-Math.abs(p.persistence-p.observed),0)/keep.length;
                        if(!(Math.abs(+read-score)<=0.000000501))
                            throw Error('wrong retained MAE difference '+feed+' '+index);
                        const change = Math.abs(block.without[key]-omissions.all[key]);
                        if(omitted && change>max) {max=change;best=index;}
                    }
                    if (best>=0) {
                        el('sensitivity-jump').click();
                        if (+el('sensitivity-index').value!==best+1 ||
                            !el('sensitivity-answer').textContent.includes(`${omissions[key].reversals} of ${omissions[key].omissions}`))
                            throw Error('wrong largest half-hour change '+feed+' '+key);
                        checkPlot('sensitivity-plot',3);
                    }
                }
                el('band-panel').open = true;
                el('endpoint-panel').open = true;
                const q = bands.feeds[feed];
                const n = q.forecasts.length;
                if(el('band-panel').hidden || +el('band-index').max !== Math.max(1,n) ||
                   !el('band-scope').textContent.includes(`${n} of ${q.shared}`))
                    throw Error('wrong interval coverage '+feed);
                for (const method of ['online', 'persistence']) {
                    select('band-model', method);
                    for (const [i, mode] of ['fixed','rolling'].entries()) {
                        const cells = el('band-scores').rows[i].cells;
                        const m = q[method]?.[mode];
                        if(cells[1].textContent !== (m ? `${m.covered}/${n}` : '—') ||
                           (m && Math.abs(Number(cells[3].textContent.replaceAll(',','')) - m.mean_score) > .000501))
                            throw Error('wrong band score '+feed+' '+method);
                        const v = el('endpoint-costs').rows[i].cells;
                        const parts = endpoints.feeds[feed][method]?.[mode];
                        const cost = j => Number(v[j].textContent.replaceAll(',',''));
                        if (!m ? (parts || v[1].textContent !== '—') :
                            (v[1].textContent !== `${parts.below}/${parts.above}` ||
                             parts.below + parts.above + m.covered !== n ||
                             Math.abs(cost(2) - 20*parts.lower_pinball) > .000501 ||
                             Math.abs(cost(3) - 20*parts.upper_pinball) > .000501 ||
                             Math.abs(cost(2)+cost(3) - m.mean_score) > .001001))
                            throw Error('wrong endpoint contributions '+feed+' '+method+' '+mode);
                    }
                    for (const i of [0, n-1]) {
                        const p = q.forecasts[i];
                        if(!p) continue;
                        move('band-index',i+1);
                        const bars = el('bands').children;
                        if(!el('band-example').textContent.includes(`Minute ${p.issue_minute} · ${p.available} answers`) ||
                            bars.length !== 2 || [...bars].some((bar,j) => {
                                const hit = p[method].error <= p[method][j ? 'rolling' : 'fixed'];
                                return !bar.querySelector('span').clientWidth ||
                                       !bar.textContent.endsWith(hit ? 'inside' : 'outside');
                            })) throw Error('wrong ranges '+feed+' '+method+' '+i);
                    }
                }
                if(el('horizon-panel').hidden !== (feed === 'weather') ||
                    el('recent-panel').hidden !== (feed === 'weather') ||
                     el('gaussian-panel').hidden !== (feed === 'weather') ||
                     el('blend-panel').hidden !== (feed === 'weather') ||
                   el('probability-panel').hidden !== (feed === 'weather'))
                    throw Error('wrong transport experiment visibility');
                if(feed !== 'weather') {
                    el('probability-panel').open = true;
                    const {forecasts, later, scores} = changes.feeds[feed];
                    if(+el('probability-index').max !== Math.max(1,forecasts.length) ||
                       !el('probability-scope').textContent.includes(`${later.scored} of ${forecasts.length}`))
                        throw Error('wrong change coverage '+feed);
                    for(const i of [0, ...[false,true].map(v => forecasts.findIndex(p => p.changed === v)),
                                      forecasts.length-1]) {
                        const p = forecasts[i];
                        if(!p) continue;
                        move('probability-index',i+1);
                        if(!el('answer').hidden ||
                           !el('probability-question').textContent.includes(`Minute ${p.issue_minute} ·`))
                            throw Error('change question or hidden answer '+feed);
                        el('reveal').click();
                        const message = el('answer').textContent;
                        if(el('answer').hidden || !message ||
                           (p.status === 'answered' && (!message.startsWith(p.changed ? 'Changed:' : 'No change:') ||
                              !message.includes('online '+p.online_loss.toFixed(4)))) ||
                           (p.status === 'pending' && !message.includes('capture ended')))
                            throw Error('wrong change answer '+feed+' '+i);
                    }
                    el('brier-panel').open = true;
                    for (const [i, loss] of ['0.2025','0.3025','0.2025'].entries()) {
                        if(i) el('brier-swap').click();
                        if(!el('brier-pair').textContent.endsWith(loss) ||
                           el('brier-swap').getAttribute('aria-pressed') !== String(i === 1))
                            throw Error('swapped Brier forecast');
                    }
                    for(const [i, key] of ['online','frequency','no_change'].entries()) {
                        select('probability-model', key);
                        const m = scores?.[key];
                        const cells = el('probability-scores').rows[i].cells;
                        const bars = el('reliability-bins').children;
                        if(cells[1].textContent !== (m ? m.brier.toFixed(4) : '—') ||
                           cells[3].textContent !== (m ? m.f1.toFixed(3) : '—') ||
                           bars.length !== (m ? 5 : 0) || [...bars].some((group, j) => {
                               const bin = m.bins[j], bar = group.querySelector('span');
                               if(!bin.count) return bar.className || !group.textContent.includes('No answers');
                               return !bar.clientWidth || !group.textContent.endsWith('n='+bin.count) ||
                                  ['predicted','observed'].some(name =>
                                      bar.style.getPropertyValue('--'+name) !== bin[name]*100+'%');
                            })) throw Error('wrong Brier, F1 or reliability diagram '+feed+' '+key);
                        const d = m?.decomposition, parts = el('brier-parts').rows;
                        if(parts.length !== 6 || [d?.uncertainty,d?.resolution,d?.reliability,d?.grouped_brier,
                            d?.within_bin,m?.brier].some((x,j) => {
                              const cell = parts[j].cells[1].textContent;
                              return x == null ? cell !== '—' : !(Math.abs(Number(cell)-x) <= 0.000000501);
                            }) || document.documentElement.scrollWidth > innerWidth)
                            throw Error('wrong grouped Brier '+feed+' '+key);
                    }
                }
                if(feed !== 'weather') {
                    el('recent-panel').open = true;
                    const {forecasts,blocks,scores} = recent.feeds[feed];
                    const format = x => x == null ? '—' : x.toFixed(5);
                    if(+el('recent-index').max !== Math.max(1, forecasts.length) ||
                       el('recent-blocks').rows.length !== blocks.length)
                        throw Error('wrong recent history or block count '+feed);
                    const eligible = forecasts.filter(p=>p.scored);
                    for (let cut=0; cut<=100; cut++) {
                        if (cut===25 || cut===50) el(cut===25?'alert-quarter':'alert-half').click();
                        else move('alert-cut',cut);
                        const counts = [0,0,0,0];
                        for (const p of eligible) counts[2*Number(p.changed)+Number(p.recent>cut/100)]++;
                        const ties = eligible.filter(p=>p.recent===cut/100).length;
                        const cells = [...el('alert-matrix').querySelectorAll('td')];
                        if (el('alert-position').value!==cut+'%' || cells.length!==4 ||
                            counts.some((n,i)=>+cells[i].textContent!==n) ||
                            !el('alert-caption').textContent.includes(`· ${ties} at exactly ${cut}%`) ||
                            (eligible.length && !el('alert-answer').textContent.includes(`= ${counts[1]+3*counts[2]} points`)) ||
                            document.documentElement.scrollWidth>innerWidth)
                            throw Error('wrong decision table '+feed+' '+cut);
                    }
                    el('alert-half').click();
                    for(const [i,key] of ['recent','frequency','online'].entries()) {
                        const m = scores?.[key];
                        const cells = el('recent-scores').rows[i].cells;
                        if(['brier','log_loss','average_precision'].some((k,j) => cells[j+1].textContent !== format(m?.[k])))
                            throw Error('wrong recent scores '+feed+' '+key);
                    }
                    for(const i of [0, ...blocks.map(b => forecasts.findIndex(p => p.issue_minute >= b.from_minute)), forecasts.length-1]) {
                        const p = forecasts[i];
                        if(!p) continue;
                        move('recent-index',i+1);
                        const ticks = [...el('recent-history').children];
                        const b = blocks.find(b => b.from_minute <= p.issue_minute && p.issue_minute < b.until_minute);
                        const selected = el('recent-blocks').querySelectorAll('.selected');
                        if(ticks.length !== 32 || ticks.some((t,j) => !t.clientWidth || !t.clientHeight ||
                            t.classList.contains('change') !== !!((p.recent_bits >>> (31-j)) & 1)) ||
                            !el('recent-question').textContent.startsWith(`Minute ${p.issue_minute} ·`) ||
                            selected.length !== 1 || selected[0].cells[2].textContent !== format(b.mean_brier_delta) ||
                            (p.scored && !el('recent-answer').textContent.includes('recent '+format(p.recent_loss))) ||
                            (p.status === 'pending' && !el('recent-answer').textContent.includes('waiting')) ||
                            document.documentElement.scrollWidth > innerWidth)
                            throw Error('wrong recent strip, score or layout '+feed+' '+i);
                    }
                }
                if(feed !== 'weather') {
                    el('gaussian-panel').open = true;
                    for(const r of [1,10,4]) {
                        move('likelihood',r);
                        const bars = [...el('clues').children];
                        if (bars.length !== 2 || bars.some((bar,i) => {
                            const odds = r ** (i + 1);
                            return !bar.querySelector('span').clientWidth ||
                                bar.querySelector('output').value !== (100*odds/(1+odds)).toFixed(1)+'%';
                        })) throw Error('duplicate clue odds '+r);
                    }
                    const {forecasts,blocks,scores} = gaussian.feeds[feed];
                    const format = x => x == null ? '—' : x.toFixed(5);
                    if (+el('gaussian-index').max !== Math.max(1,forecasts.length) ||
                        el('gaussian-blocks').rows.length !== blocks.length ||
                        el('gaussian-worst').disabled !== !scores ||
                        !el('clue-cost').textContent.includes('0.6400 and 0.8858'))
                        throw Error('Gaussian question count or cost '+feed);
                    for(const [i,key] of ['gaussian','frequency','online'].entries()) {
                        const m = scores?.[key], cells = el('gaussian-scores').rows[i].cells;
                        if(cells[1].textContent !== format(m?.brier) || cells[2].textContent !== format(m?.log_loss) ||
                           cells[3].textContent !== String(m?.confident_errors ?? '—'))
                            throw Error('wrong Gaussian comparison '+feed+' '+key);
                    }
                    const maxError = Math.max(...forecasts.filter(p => p.scored).map(p => p.gaussian_loss));
                    const worst = forecasts.findIndex(p => p.scored && p.gaussian_loss === maxError);
                    for(const i of [forecasts.length - 1, 0, worst]) {
                        const p = forecasts[i];
                        if (!p) continue;
                        if(i === worst) el('gaussian-worst').click();
                        else move('gaussian-index',i+1);
                        const b = blocks.find(b => b.from_minute <= p.issue_minute && p.issue_minute < b.until_minute);
                        const selected = el('gaussian-blocks').querySelectorAll('.selected');
                        const ans = el('gaussian-answer').textContent;
                        if(+el('gaussian-index').value !== i+1 ||
                           !el('gaussian-question').textContent.startsWith(`Minute ${p.issue_minute} ·`) ||
                           !el('gaussian-input').textContent.includes(`scaled level ${format(p.features[0])}`) ||
                           selected.length !== 1 || selected[0].cells[2].textContent !== format(b.mean_brier_delta) ||
                           (p.scored && !ans.includes('Gaussian '+format(p.gaussian_loss))) ||
                           (p.status === 'pending' && !ans.includes('waiting')) ||
                           document.documentElement.scrollWidth > innerWidth)
                            throw Error('Gaussian answer, selection or layout '+feed+' '+i);
                    }
                }
                if(feed !== 'weather') {
                    const {forecasts, scores} = blend.feeds[feed];
                    el('blend-panel').open = true;
                    const cells = el('blend-scores').rows;
                    const matches = (cell,v) => v == null ? cell.textContent==='—' :
                        Math.abs(+cell.textContent-v) <= 0.000000501;
                    const chance = (cell,v) => Math.abs(parseFloat(cell.textContent)-100*v) <= 0.050001;
                    if (+el('blend-index').max !== Math.max(1,forecasts.length))
                        throw Error('wrong blend issue count '+feed);
                    for(const i of [0, Math.floor(forecasts.length/2), forecasts.length-1]) {
                        const p = forecasts[i];
                        if(!p) continue;
                        move('blend-index', i+1);
                        checkPlot('blend-plot', 2, forecasts.length===1);
                        if(cells.length!==5 || !el('blend-question').textContent.includes(`${p.prior_updates} earlier answers`))
                            throw Error('wrong Ridge training history '+feed);
                        const loss = v => p.scored ? (Number(p.changed)-v)**2 : null;
                        for(const [j,key] of ['recent','gaussian','equal','adaptive'].entries()) {
                            const row = cells[j].cells;
                            if(!chance(row[1],p[key]) || !matches(row[2],loss(p[key])) || !matches(row[3],scores?.[key]))
                                throw Error('wrong blend table '+feed+' '+key);
                        }
                        for(const weight of [0, 50, 100, 37]) {
                            move('blend-weight',weight);
                            const trial = p.gaussian + weight/100*(p.recent-p.gaussian);
                            const row = cells[4].cells;
                            if (!chance(row[1],trial) || !matches(row[2],loss(trial)) || row[3].textContent!=='—' ||
                                !matches(cells[3].cells[3], scores?.adaptive) ||
                                document.documentElement.scrollWidth > innerWidth)
                                throw Error('blend slider or layout '+feed+' '+i+' '+weight);
                        }
                    }
                }
                if(feed !== 'weather') {
                    el('horizon-panel').open = true;
                    const q = horizon.feeds[feed];
                    const rows = q.forecasts;
                    if(+el('horizon-index').max !== Math.max(1,rows.length) ||
                       !el('horizon-counts').textContent.includes(`${q.later.comparable} of ${rows.length}`))
                        throw Error('wrong five-minute coverage '+feed);
                    for(const i of [0,rows.findIndex(p => p.status === 'answered'),rows.length-1]) {
                        const p = rows[i];
                        if(!p) continue;
                        move('horizon-index', i+1);
                        const message = el('horizon-example').textContent;
                        const score = el('horizon-scores').rows[0].cells;
                        if(!message.includes(`Minute ${p.issue_minute} ·`) ||
                           (p.status === 'answered' && !message.includes((p.lead_ms/1000).toFixed(3)+' s')) ||
                           Math.abs(Number(score[1].textContent.replaceAll(',','')) - p.online) > .000501 ||
                           (q.scores && Math.abs(Number(score[2].textContent.replaceAll(',','')) - q.scores.online.mae) > .000501))
                            throw Error('wrong five-minute issue '+feed+' '+i);
                    }
                }
                if(el('traffic-panel').hidden !== (feed !== 'traffic'))
                    throw Error('wrong traffic panel visibility');
                if(feed === 'traffic') {
                    el('traffic-panel').open = true;
                    for(const index of [0,traffic.blocks.length-1,'']) {
                        select('lag-block', index);
                        const block = index === '' ? traffic.total : traffic.blocks[index];
                        const score = el('lag-scores').querySelector('tr.selected').cells[1];
                        const expected = block.scores?.lookback.mae.toFixed(3) ?? '—';
                        if(score.textContent.replaceAll(',','') !== expected ||
                           !el('lag-scope').textContent.startsWith(block.targets+' targets') ||
                           document.documentElement.scrollWidth > innerWidth)
                            throw Error('wrong traffic block '+index);
                    }
                }
                const rows = data[feed];
                const dialog = el('practice'), entry = el('practice-input');
                const guesses = el('practice-scores');
                el('try-forecast').click();
                if(!dialog.open || document.activeElement !== entry || guesses.rows.length)
                    throw Error('practice did not start fresh for '+feed);
                for(const invalid of ['', '100001']) {
                    entry.value = invalid;
                    el('practice-form').requestSubmit();
                    if(entry.validity.valid || !el('practice-result').hidden || guesses.rows.length)
                        throw Error('invalid forecast scored');
                }
                entry.value='';
                const totals = [0,0,0];
                let i = Math.floor(rows.length/2);
                for(let turn=1;turn<=3;turn++) {
                    const p = rows[i];
                    if(!el('practice-question').textContent.includes(stamp(p.issued_ms)) ||
                       !el('practice-result').hidden || el('practice-answer').textContent ||
                       guesses.rows.length || entry.value) throw Error('wrong question or answer already shown');
                    const history = el('practice-history').textContent.split(' → ').map(v=>Number(v.replaceAll(',','')));
                    if(history.length!==5 || history.some((v,j)=>Math.abs(v-rows[i-4+j].persistence)>.0001))
                        throw Error('unexpected clues '+feed);
                    const guess = turn===1 ? p.persistence : p.persistence + .25;
                    if(turn===1) el('practice-repeat').click();
                    else {
                        entry.value=guess;
                        el('practice-form').requestSubmit();
                    }
                    el('practice-repeat').click();
                    if(guesses.rows.length!==3 || el('practice-result').hidden ||
                       !el('practice-count').textContent.startsWith(turn+' answered') ||
                       !el('practice-answer').textContent.includes(clock(p.received_ms)) ||
                       !el('practice-answer').textContent.includes(seconds(p.event_s*1000 - p.issued_ms)) ||
                       dialog.scrollWidth>dialog.clientWidth || dialog.getBoundingClientRect().right>innerWidth)
                        throw Error('wrong practice reveal or overflow '+feed);
                    for(const [j, y] of [guess, p.online, p.persistence].entries()) {
                        const miss=Math.abs(y-p.observed);
                        totals[j]+=miss;
                        const cells=guesses.rows[j].cells;
                        if([y,miss,totals[j]/turn].some((v,k)=>
                            Math.abs(v-Number(cells[k+1].textContent.replaceAll(',','')))>.005001))
                            throw Error('practice score '+feed);
                    }
                    i=rows.findIndex(q=>q.issued_ms>=p.received_ms);
                    if(i<0) throw Error('need more archive questions '+feed);
                    el('practice-next').click();
                }
                el('practice-reset').click();
                if(!el('practice-question').textContent.startsWith('Question 1 ') || entry.value || guesses.rows.length)
                    throw Error('practice reset');
                el('practice-close').click();
                const split = holdout.feeds[feed];
                const picked = el('holdout').querySelector('tr.selected');
                const rate = split.rates.indexOf(split.selected_eta);
                if(split.prefix_targets + split.crossing_targets + split.later_targets !== rows.length ||
                   parseFloat(picked.cells[0].textContent) !== split.selected_eta ||
                   Math.abs(parseFloat(picked.cells[2].textContent.replaceAll(',','')) -
                     split.later.online[rate].mae) > .000051)
                    throw Error('chronological check '+feed);
                const later = rows.filter(p => p.issued_ms > holdout.cutoff_ms);
                if(el('warning-panel').hidden || el('warning').rows.length !== 3)
                    throw Error('missing warning-time comparison '+feed);
                for(const [i, w] of split.later.warning.entries()) {
                    const cells = el('warning').rows[i].cells;
                    const kept = later.filter(p => p.event_s*1000 - p.issued_ms >= w.minimum_s*1000);
                    const receipt = later.filter(p => p.received_ms - p.issued_ms >= w.minimum_s*1000);
                    if(+cells[1].textContent !== kept.length || +cells[2].textContent !== receipt.length ||
                       [w.online_mae,w.frozen_mae,w.persistence_mae].some((v,j) =>
                           cells[j+3].textContent !== (v == null ? '—' : v.toFixed(3))))
                        throw Error('wrong warning counts or errors '+feed+' '+i);
                }
                for(const mode of ['mae','contribution']) {
                    select('cost', mode);
                    const parts = [split.later.unchanged,split.later.changed];
                    for(const [i, g] of parts.entries()) {
                        const cells = el('groups').rows[i].cells;
                        const display = v => v == null ? '—' : v.toLocaleString('en-US',
                            {minimumFractionDigits:4,maximumFractionDigits:4});
                        if(el('change-panel').hidden || Number(cells[1].textContent) !== g.targets ||
                           ['online','frozen','persistence'].some((key,j) =>
                             cells[j+2].textContent !== display(g[key][mode])))
                            throw Error('wrong error group '+feed+' '+mode);
                    }
                }
                if(+el('target').max !== rows.length || el('calls').rows.length !== 3 ||
                   el('scores').rows.length !== 3 || !el('scope').textContent.includes(rows.length))
                    throw Error('missing forecasts or clocks '+feed);
                for(const method of ['online','frozen','persistence']) {
                    select('method', method);
                    move('target', rows.length);
                    const p = rows.at(-1);
                    const chosen = el('scores').querySelector('tr.selected td');
                    const num = s => Number(s.replaceAll(',',''));
                    if(Math.abs(num(chosen.textContent)-p[method]) > .005001 ||
                        el('issued').textContent !== new Date(p.issued_ms).toISOString().slice(11,23) ||
                        el('measured').textContent !== new Date(p.event_s*1000).toISOString().slice(11,23))
                        throw Error('displayed forecast differs from archive '+feed);
                    checkPlot('trace', 2, rows.length === 1);
                }
            }
            el('play').click();
            const limit = performance.now() + 3000;
            while(+el('target').value === 1 && performance.now() < limit) await frame();
            el('play').click();
            if(+el('target').value <= 1 || el('play').textContent !== 'Play') throw Error('replay controls');
            move('block', 1);
            const before = el('errors').textContent;
            el('flip').click();
            const shift = await json('drift.json');
            if(before === el('errors').textContent || !el('rows').textContent.startsWith(shift.shift_after+1) ||
                !el('recovery').textContent.includes(shift.recovered_after)) throw Error('drift window');
            checkPlot('shift',3);
            for(const detail of document.querySelectorAll('details')) detail.open = true;
            const seeds = await json('drift-seeds.json');
            if(el('seed-panel').hidden || el('seed').options.length !== seeds.draws.length + 1)
                throw Error('missing paired seeds');
            for(const pair of [seeds.draws[0], seeds.draws.at(-1), seeds.medians]) {
                select('seed', pair[0].seed ?? '');
                for(const [i, draw] of pair.entries()) {
                    const cells = el('draws').rows[i].cells;
                    if(cells[2].textContent !== (draw.shock?.online_rmse ?? draw.shock_rmse).toFixed(5) ||
                       cells[4].textContent !== String(draw.recovered_after ?? '—'))
                        throw Error('wrong paired drift results');
                }
            }
            const batches = await json('drift-batches.json');
            const shock = (batches.shift_after - batches.warmup) / batches.window;
            for (const [i, s] of batches.schedules.entries()) {
                if (i === 0) continue;
                select('batch-size', i);
                for (const draw of [s.draws[0],s.draws.at(-1),null]) {
                    select('batch-seed', draw?.seed ?? '');
                    const cells = el('batch-scores').rows[0].cells;
                    const rmse = (draw?.rmse ?? s.median_rmse)[shock];
                    const recovery = draw ? draw.recovered_after : s.median_recovery;
                    if(cells[2].textContent !== rmse.toFixed(4) ||
                       cells[4].textContent !== String(recovery ?? '—') ||
                       !el('batch-missing').textContent.startsWith(s.deliveries+' deliveries'))
                        throw Error('wrong batch delivery result '+i);
                    checkPlot('batch-plot',2);
                }
            }
            const alarms = await json('drift-alarms.json');
            for (const s of alarms.scenarios) {
                select('alarm-case', s.regime);
                for (const d of [s.draws[0], s.draws.at(-1)]) {
                    select('alarm-seed', d.seed);
                    const cells = el('alarm-scores').rows[0].cells;
                    if (cells[1].textContent !== d.after[1].toFixed(5) ||
                        cells[2].textContent !== d.end[1].toFixed(5) ||
                        el('alarm-jump').disabled !== (d.alarm == null) ||
                        !el('alarm-total').textContent.includes('False alarms: '+s.false_alarms) ||
                        el('alarm-outcome').textContent.startsWith('False alarm') !== d.false_alarm)
                        throw Error('wrong reset comparison '+s.regime);
                    move('alarm-block',1);
                    checkPlot('alarm-plot',3);
                    if (d.alarm != null) {
                        el('alarm-jump').click();
                        const k = (d.alarm-alarms.warmup)/alarms.window;
                        if (+el('alarm-block').value !== k ||
                            !el('alarm-current').textContent.includes('takes effect next row'))
                            throw Error('wrong reset time');
                        move('alarm-block', k+1);
                        if (!el('alarm-current').textContent.includes(d.windows[k][1].toFixed(4)))
                            throw Error('wrong post-reset prediction error');
                    }
                }
            }
            const paired = await json('load-comparison.json');
            if(el('paired').rows.length !== 2 ||
                !el('shared').textContent.includes(paired.matched.pairs+' pairs'))
                throw Error('missing matched load windows');
            el('match-panel').open = true;
            await frame();
            const {rows: matches, deltas} = paired.matched;
            const formatDelta = v => (v>0 ? '+' : '') + v.toLocaleString('en-US');
            const logs = await Promise.all(['paced','optimized'].map(async name =>
                (await (await fetch(name+'/windows.jsonl')).text()).trim().split('\n').map(s => JSON.parse(s))));
            const gap = Math.max(...matches.map(r => Math.abs(r.delta.misses)));
            const totalChange = matches.reduce((n, r) => n + r.delta.misses, 0);
            if (!el('matched-misses').textContent.includes(`Total change: ${formatDelta(totalChange)} rows`))
                throw Error('wrong total across matched windows');
            if (+el('match-index').max !== matches.length || el('match-jump').disabled !== (gap===0))
                throw Error('wrong match count or largest gap');
            for (const [metric, stats] of Object.entries(deltas)) {
                select('match-metric',metric);
                const result = el('match-summary').textContent;
                if (!result.includes(`Median change: ${formatDelta(stats.median_x2 / 2)} `) ||
                    !result.includes(`${stats.lower} lower, ${stats.tied} tied, ${stats.higher} higher`) ||
                    (metric !== 'misses' && !el('match-bounds').textContent.includes(
                        `${formatDelta(stats.lo_x2 / 2)} to ${formatDelta(stats.hi_x2 / 2)} ns`)))
                    throw Error('wrong median or bounds: '+metric);
                checkPlot('match-plot',2);
                for (const k of [1,matches.length,'jump']) {
                    if (k === 'jump' && !gap) continue;
                    if (k === 'jump') el('match-jump').click();
                    else move('match-index',k);
                    const i = +el('match-index').value-1;
                    const {baseline:a,candidate:b,delta:d} = matches[i];
                    const answer = el('match-answer').textContent;
                    if ((k === 'jump' ? Math.abs(d.misses) !== gap : i+1 !== k) ||
                        !el('match-caption').textContent.includes(`#${a.window} and optimized #${b.window}`) ||
                        !answer.includes(`deadlines: ${formatDelta(d.misses)} rows`) ||
                        (metric !== 'misses' && d[metric] && !answer.includes(`change: ${formatDelta(d[metric].ns)} ns`)))
                        throw Error('bad matched selection '+i+' '+metric);
                    for (const [j,side] of [a,b].entries()) {
                        const w = logs[j][side.window - 1];
                        const fields = [new Date(side.start_ms).toISOString().slice(11,23),
                            ...[w.late,w.dropped,w.predict_ns?.p99,w.update_ns?.p99,w.response_ns?.p99]
                                .map(x => x?.toLocaleString('en-US') ?? '—')];
                        if (fields.some((v,l) => el('match-values').rows[l].cells[j+1].textContent !== v))
                            throw Error('matched window differs from log '+side.window);
                    }
                    if (document.documentElement.scrollWidth > innerWidth)
                        throw Error('match panel overflow at '+innerWidth);
                }
            }
            const trio = await json('together/comparison.json');
            el('together-panel').open = true;
            await frame();
            const workers = await Promise.all(['a','b','c'].map(async name =>
                (await (await fetch('together/'+name+'/windows.jsonl')).text()).trim().split('\n').map(s => JSON.parse(s))));
            const totalMissed = workers.map(ws => ws.slice(1,23).reduce((n,w) => n+w.late+w.dropped,0));
            if (!el('together-result').textContent.includes(
                `B − A ${formatDelta(totalMissed[1]-totalMissed[0])}, C − B ${formatDelta(totalMissed[2]-totalMissed[1])}`))
                throw Error('wrong missed-offer totals');
            for(const metric of ['misses','predict','update','response']) {
                select('together-metric',metric);
                checkPlot('together-plot',2);
                for(const k of [2,11,23]) {
                    move('together-index',k);
                    const xs = workers.map(ws => ws[k-1]);
                    const read = w => metric==='misses' ? w.late+w.dropped : w[metric+'_ns']?.p99;
                    const [a,b,c] = xs.map(read);
                    const answer = el('together-answer').textContent;
                    const diff = (x,y) => x==null || y==null ? 'no paired samples' : formatDelta(x-y);
                    if (!answer.includes(`Window ${k}: B − A ${diff(b,a)}`) ||
                        !answer.includes(`C − B ${diff(c,b)}`) ||
                        xs.some((w,i) => [w.late,w.dropped,w.late+w.dropped].some((v,j) =>
                            el('together-values').rows[j].cells[i+1].textContent!==v.toLocaleString('en-US'))) ||
                        document.documentElement.scrollWidth > innerWidth)
                        throw Error('simultaneous workers '+metric+' '+k+' at '+innerWidth);
                }
            }
            const widest = trio.widest_control_gap;
            if(el('together-jump').disabled !== (widest.misses_c_minus_b===0))
                throw Error('wrong control gap state');
            if (widest.misses_c_minus_b) {
                el('together-jump').click();
                if(+el('together-index').value !== widest.window || el('together-metric').value !== 'misses')
                    throw Error('wrong largest control gap');
            }
            el('csv-panel').open = true;
            for(const reader of ['original','selected']) {
              const csvStudy = await json(reader==='original' ? 'csv-scale.json' : 'csv-selected.json');
              select('csv-reader',reader);
              for(const mode of ['forecast','changes']) {
                select('csv-mode', mode);
                const costs = el('csv-costs').rows;
                if(costs.length !== 3) throw Error('missing CSV scaling trial');
                for(const [i,t] of csvStudy.trials.entries()) {
                    const run = t[mode];
                    const speed = run.wall_ns.map(ns=>Math.round(1e9*t.rows/ns)).sort((a,b)=>a-b)[1];
                    const cells = [...costs[i].cells].map(c=>c.textContent.replaceAll(',',''));
                    if(+cells[0]!==t.rows || +cells[1]!==speed || +cells[3]!==run.checkpoint_bytes ||
                       (run.peak_bytes==null ? cells[2]!=='—' : Math.abs(+cells[2]-run.peak_bytes/2**20)>.005001))
                        throw Error('CSV scaling table '+mode+' '+t.rows);
                }
                if(!el('csv-pause').textContent.includes(csvStudy.trials.at(-1).pause.toLocaleString('en-US')) ||
                   document.documentElement.scrollWidth > innerWidth)
                    throw Error('CSV scaling panel at '+innerWidth);
              }
            }
            const timings = await json('timings.json');
            el('timing-panel').open = true;
            await frame();
            let groupIndex = 0;
            for(const {file, sha256, groups} of timings) {
                const bytes = await (await fetch(file)).arrayBuffer();
                const hash = await crypto.subtle.digest('SHA-256', bytes);
                if([...new Uint8Array(hash)].map(x => x.toString(16).padStart(2,'0')).join('') !== sha256)
                    throw Error('timing source differs: '+file);
                for(const group of groups) {
                    select('timing-group', groupIndex++);
                    const choice = el('timing-group').selectedOptions[0].text;
                    if (!choice || choice.includes('undefined')) throw Error('missing experiment name '+file);
                    for(const key of ['comparison','control']) {
                        select('timing-kind',key);
                        const s = group[key];
                        const ratio = x => x.toLocaleString('en-US',{minimumFractionDigits:3, maximumFractionDigits:3})+'×';
                        const number = node => +node.textContent.replaceAll(',','');
                        const rows = el('timing-rows').rows;
                        const unit = file === 'timing-reproduce.txt' ? 'per poll' : 'per row';
                        if(rows.length !== 8 || !el('timing-source').hasAttribute('download') ||
                           !el('timing-caption').textContent.includes(unit) ||
                           !el('timing-pair').textContent.includes(unit) ||
                           el('timing-source').getAttribute('href') !== file ||
                           !el('timing-result').textContent.includes('ratio: '+ratio(s.median)) ||
                           !el('timing-result').textContent.includes(ratio(s.ratio_of_medians)) ||
                           ![s.left_first,s.right_first].every(v => el('timing-order').textContent.includes(ratio(v))))
                            throw Error('incorrect timing summary '+file+' '+key);
                        for(const [i,r] of group.rounds.entries()) {
                            const p = r[key], cells = rows[i].cells;
                            const side = key === 'comparison' ? ['A','B'] : ['B₁','B₂'];
                            if(cells[1].textContent !== side[+r.right_first] ||
                               Math.abs(number(cells[2])-p.left_ns) > .00501 ||
                               Math.abs(number(cells[3])-p.right_ns) > .00501 ||
                               cells[4].textContent !== ratio(p.left_ns/p.right_ns))
                                throw Error('incorrect timing row '+file+' '+key+' '+i);
                        }
                        move('timing-index',2);
                        if(!el('timing-pair').textContent.includes(ratio(group.rounds[1][key].ratio)) ||
                           el('timing-rows').querySelector('.selected') !== el('timing-rows').rows[1] ||
                           document.documentElement.scrollWidth > innerWidth)
                            throw Error('timing selection or layout '+file+' '+key);
                        checkPlot('timing-plot',2);
                    }
                }
            }
            if(groupIndex !== el('timing-group').options.length) throw Error('missing timing experiment');
            for (const [length, file] of [['short','waits.json'], ['long','waits-long.json'], ['heavy','waits-burst.json'], ['burst','bursts.json']]) {
                const waits = await json(file);
                select('wait-length', length);
                const sample = t => t.window ?? t.report.total;
                for (const mode of ['control','trial']) {
                    select('wait-pair', mode);
                    const pairs = waits.pairs.filter(p => p.control === (mode === 'control'));
                    if (el('waits').rows.length !== pairs.length) throw Error('missing wait trials');
                    const bars = el('rounding').children;
                    if(bars.length !== pairs.length ||
                        [...bars].some(bar => !bar.querySelector('span').clientWidth || /NaN/.test(bar.title)))
                        throw Error('missing bin ranges');
                    if (length === 'short' && !el('rounding-result').textContent.includes(
                        mode === 'control' ? '3 lower, 0 higher, 5 unresolved' : '8 lower, 0 higher, 0 unresolved'))
                        throw Error('rounding check disagrees with the Rust replay');
                    if (el('long-note').hidden !== (length !== 'long' || mode === 'control') ||
                        (length === 'long' && (waits.trial_seconds !== 300 ||
                         !el('rounding-result').textContent.includes(mode === 'control'
                           ? '3 lower, 1 higher, 4 unresolved' : '-2,490,367 to -2,293,761 ns'))))
                        throw Error('five-minute wait results disagree with the Rust replay');
                    if (el('burst-note').hidden !== (length !== 'burst' || mode === 'control') ||
                        (length === 'burst' && !el('rounding-result').textContent.includes(
                        mode === 'control' ? '1 lower, 3 higher, 4 unresolved' : '-262,143 to -1 ns')))
                        throw Error('burst results disagree with the Rust replay');
                    if (el('heavy-note').hidden !== (length !== 'heavy' || mode === 'control') ||
                        (length === 'heavy' && !el('rounding-result').textContent.includes(
                        mode === 'control' ? '3 lower, 2 higher, 3 unresolved' : '-2,424,831 to -2,228,225 ns')))
                        throw Error('burst wait results disagree with the Rust replay');
                    for (const [i, pair] of pairs.entries()) {
                        const cells = el('waits').rows[i].cells;
                        const p99 = t => sample(t).response_ns.p99;
                        const change = (p99(pair.candidate) - p99(pair.baseline)) / 1e6;
                        if(cells[1].textContent !== (pair.baseline_first ? 'A' : 'B') ||
                           Math.abs(Number(cells[4].textContent) - change) > .000501)
                             throw Error('wrong wait pair '+length+' '+mode+' '+i);
                    }
                    for (const [col, side] of [[1,'baseline'],[2,'candidate']]) {
                        const total = get => pairs.reduce((n,p) => n + get(p[side]),0);
                        const count = i => +el('wait-cost').rows[i].cells[col].textContent.replaceAll(',','');
                        const offer = total(t => sample(t).completed + sample(t).dropped);
                        if(count(4) !== total(t => sample(t).late) ||
                           count(5) !== total(t => sample(t).dropped) ||
                           (length === 'burst' ? el('wait-cost').rows.length !== 6 : count(6) !== total(t => t.sleeps)) ||
                           !el('wait-result').textContent.includes(offer.toLocaleString('en-US')))
                           throw Error('wrong wait totals '+length+' '+mode+' '+side);
                    }
                }
            }
            for(const name of ['paced','optimized','unpaced']) {
                select('run', name);
                const report = await json(name+'/report.json');
                const windows = logs[['paced','optimized'].indexOf(name)];
                const quarters = el('memory-quarters').textContent;
                if (windows) {
                    const misses = windows.reduce((n,w) => n+w.late+w.dropped, 0);
                    if (!el('deadlines').textContent.startsWith(misses.toLocaleString('en-US')+' of '))
                        throw Error('missed offer count '+name);
                    const q = Math.floor(windows.length/4);
                    for(const group of [windows.slice(0,q),windows.slice(-q)]) {
                        const rss = group.map(w=>w.end_bytes).sort((a,b)=>a-b);
                        const middle = (rss[(q-1)>>1]+rss[q>>1])/2097152;
                        if (q && !quarters.includes(middle.toFixed(3)+' MiB'))
                            throw Error('wrong median quarter memory '+name);
                    }
                } else if (quarters) throw Error('stale paced memory on unpaced run');
                if(el('windows').rows.length !== Math.ceil(report.total.until_s/report.window_seconds) ||
                    el('latencies').rows.length !== (name === 'unpaced' ? 2 : 3) ||
                    !el('load-error').textContent.includes(report.total.online_rmse.toFixed(5)) ||
                    !el('throughput').textContent.includes(report.total.completed.toLocaleString('en-US')))
                    throw Error('load summary '+name);
                for(const option of el('metric').options) {
                    if(!option.disabled) {
                        select('metric',option.value);
                        checkPlot('history',1);
                    }
                }
                await frame();
                if(document.documentElement.scrollWidth > innerWidth)
                    throw Error('streaming lesson overflow at '+innerWidth);
            }
            return true;
        "#)?;
        ensure!(ok == true, "streaming lesson failed at {width}px");
    }
    browser.eval(
        "el('feed').value='traffic'; el('feed').dispatchEvent(new Event('change')); return true",
    )?;
    let downloads = [
        "SCORES.md",
        "sensitivity.json",
        "traffic.json",
        "horizon.json",
        "intervals.json",
        "endpoints.json",
        "changes.json",
        "recent.json",
        "gaussian.json",
        "blend.json",
        "load-comparison.json",
        "together/comparison.json",
        "together/a/windows.jsonl",
        "together/b/windows.jsonl",
        "together/c/windows.jsonl",
        "timings.json",
        "csv-scale.json",
        "csv-selected.json",
        "drift-batches.json",
        "drift-alarms.json",
        "waits.json",
        "waits-long.json",
        "waits-burst.json",
        "bursts.json",
        "capture/events.jsonl",
        "series/weather.csv",
        "series/traffic.csv",
        "series/bikes.csv",
        "series/sources.json",
        "checkpoints/weather.json",
        "checkpoints/weather-bands.json",
        "checkpoints/traffic.json",
        "checkpoints/bikes.json",
        "checkpoints/traffic-changes.json",
        "checkpoints/bikes-changes.json",
        "checkpoints/traffic-recent.json",
        "checkpoints/bikes-recent.json",
        "checkpoints/traffic-gaussian.json",
        "checkpoints/bikes-gaussian.json",
        "checkpoints/traffic-blend.json",
        "checkpoints/bikes-blend.json",
        "paced/windows.jsonl",
        "optimized/windows.jsonl",
        "unpaced/windows.jsonl",
    ];
    for path in downloads {
        // Check one actual browser download per format. Chrome throttles
        // bursts of downloads from a frame, so fetch the other links in place.
        let link = format!("document.querySelector('a[download][href=\"{path}\"]')");
        let bytes = if matches!(
            path,
            "horizon.json" | "series/traffic.csv" | "capture/events.jsonl"
        ) {
            browser
                .download(&format!("{link}.click()"))
                .with_context(|| format!("downloading {path}"))?
        } else {
            let text = browser.eval(&format!(
                "const r=await fetch({link}.href,{{cache:'no-store'}});
                 if(!r.ok)throw Error(r.url);return r.text()"
            ))?;
            text.as_str()
                .context("expected a text download")?
                .as_bytes()
                .to_vec()
        };
        ensure!(
            bytes == fs::read(format!("{files}/streams/{path}"))?,
            "wrong stream download: {path}"
        );
    }
    println!(
        "Verified three replays, half-hour omissions, holdout, traffic lookback, warning times, forecast bands, change probabilities, recent histories, Gaussian likelihoods, Ridge blend, drift, deliveries, alarms, load, window pairs, simultaneous control, trial charts, paired timings and {} downloads at 1280, 390 and 320 px",
        downloads.len()
    );
    Ok(())
}

fn check_books(browser: &mut Browser, url: &str) -> Result<()> {
    for (id, _) in BOOKS {
        browser.open(&format!("{url}notebooks/{id}.html"))?;
        let downloaded = browser.download("document.querySelector('a[download]').click()")?;
        ensure!(
            downloaded == fs::read(format!("notebooks/{id}.ipynb"))?,
            "wrong {id} download"
        );
        let cells: Value = serde_json::from_slice(&downloaded)?;
        let expected: Vec<_> = cells["cells"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|cell| cell["cell_type"] == "code")
            .map(|cell| {
                serde_json::from_value::<Vec<String>>(cell["source"].clone()).map(|s| s.concat())
            })
            .collect::<Result<_, _>>()?;
        let visible = browser.eval(
            "
            const chart=document.querySelector('[data-chart]');
            const code=[...document.querySelectorAll('code.language-rust')];
            el('showCode').click();
            if (code.some(c=>c.getClientRects().length) || !chart.clientHeight)
                throw Error('reading mode should hide only code cells');
            el('showCode').click();
            if (code.some(c=>!c.getClientRects().length)) throw Error('hidden Rust cell');
            chart.scrollIntoView({block:'center'});
            const end=performance.now()+5000;
            while (!chart.querySelector('.play') && performance.now()<end) await frame();
            if (!chart.querySelector('.play') || document.documentElement.scrollWidth>innerWidth)
                throw Error('missing or overflowing notebook');
            await Promise.all([...document.querySelectorAll('.reader img')].map(el=>el.decode()));
            return code.map(el=>el.textContent.trimEnd())
        ",
        )?;
        ensure!(
            visible == json!(expected),
            "reader changed the code in {id}"
        );
        let replay = browser.download("document.querySelector('.reader a[download]').click()")?;
        ensure!(
            replay == fs::read(format!("{}/notebooks/{id}-motion.svg", site::SITE))?,
            "wrong SVG replay"
        );
    }
    browser.open(&format!("{url}notebooks/kmeans-motion.svg"))?;
    ensure!(
        browser
            .eval("return getComputedStyle(document.querySelector('.step')).display==='none'")?
            == true,
        "replay ignored reduced motion"
    );
    browser.call(
        "Emulation.setEmulatedMedia",
        json!({"features":[{"name":"prefers-reduced-motion","value":"no-preference"}]}),
    )?;
    let replay=browser.eval("
        const svg=document.documentElement;
        svg.pauseAnimations();
        return [.1,1.2,2.3,3.4,4.5].map(t=>{
            svg.setCurrentTime(t);
            return [...document.querySelectorAll('.step')].findIndex(g=>getComputedStyle(g).visibility==='visible');
        });
    ")?;
    ensure!(
        replay == json!([0, 1, 2, 3, -1]),
        "unexpected animated SVG sequence: {replay}"
    );
    Ok(())
}

pub fn lessons() -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1280, 850, 1.)?;
    browser.open(&format!("{url}#python-api"))?;
    let bound = super::catalog::entries()?
        .iter()
        .filter(|e| e.python)
        .count();
    let matches = browser.eval(
        "const start=performance.now();
        while(el('boundCount').textContent==='…' && performance.now()-start<5000)await frame();
        return el('matches').textContent",
    )?;
    ensure!(
        matches
            .as_str()
            .is_some_and(|s| s.ends_with(&format!("of {bound} estimators"))),
        "incorrect catalog filter: {matches}"
    );
    let mut snippets = vec![];
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {diffusion} = await import('./kernel-data.js');
        const spread = models.find(m=>m.id==='label-spreading');
        return Math.max(...diffusion.map(([, , reference],i) =>
            Math.abs(spread.build(5*(i+1)).height(.61,.42)-reference)));
    ",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-11),
        "label spreading disagrees with Rust at the held-out point: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {probes,estimates} = await import('./imputation-data.js');
        const model = models.find(m=>m.id==='knn-imputer');
        return Math.max(...estimates.flatMap((reference,i) => {
            const {height}=model.build(i+1);
            return probes.map((p,j)=>Math.abs(height(...p)-reference[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "imputation disagrees with Rust: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {checks,posteriors} = await import('./uncertainty-data.js');
        const model = models.find(m=>m.id==='bayesian-ridge');
        return Math.max(...posteriors.flatMap(([,reference],i) => {
            const {height}=model.build(i);
            return checks.map((p,j)=>Math.abs(height(...p)-reference[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "Bayesian predictive uncertainty disagrees with Rust: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {rates,rateChecks} = await import('./rate-data.js');
        const {sketches,angleChecks} = await import('./projection-data.js');
        const poisson = models.find(m=>m.id==='poisson');
        const projection = models.find(m=>m.id==='random-projection');
        const errors = rates.flatMap(([,ref],i)=>{
            const {height} = poisson.build(10+5*i);
            return rateChecks.map((p,j)=>Math.abs(height(...p)-ref[j]));
        });
        return Math.max(...errors,...sketches.flatMap(([,,ref],i)=>{
            const {height} = projection.build(8*(i+1));
            return angleChecks.map((p,j)=>Math.abs(2*height(...p)-ref[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "rate or distance surface disagrees with Rust: {error}"
    );
    let error=browser.eval("
        const {models}=await import('./models.js');
        const {clusterChecks,lloyd,stream,divisions,modes,exemplars,massFits,massChecks,wardCuts,birchTrees,
               prefixes,strengths,partitions}=await import('./cluster-data.js');
        const {mapChecks,stressMaps,paths,localMaps,islands}=await import('./manifold-data.js');
        const {pairedChecks,crossSvd,canonical}=await import('./paired-data.js');
        const {penaltyChecks,groupFits,validations}=await import('./penalty-data.js');
        const {robustChecks,pursuitFits,angleFits,huberFits,consensusFits}=await import('./robust-data.js');
        const {validationChecks,planes,deletedFits,marginFits,logitFits,durationFits}=await import('./validation-data.js');
        const {onlineChecks,windFits,frontFits,supportFits,audioFits,factorFits,batchChecks,batchFits,rainChecks,rainFitsByCutoff}=await import('./online-data.js');
        const {nmfChecks,noteFits,pickupFits,topicChecks,topicFits}=await import('./nonnegative-data.js');
        const {sparseChecks,brushFits,thermalFits,noteChecks,centeredFits}=await import('./sparse-data.js');
        const {marginalChecks,parcelFits,rainFits}=await import('./marginal-data.js');
        const {featureChecks,contourFits,gateFits,cafeFits,fdrChecks,fdrFits,varianceChecks,varianceFits,rfecvChecks,rfecvFits}=await import('./feature-data.js');
        const {sigmoidChecks,sigmoidFits,sensorChecks,sensorFits}=await import('./kernel-data.js');
        const {voteChecks,voteFits,fourthChecks,fourthFits}=await import('./forest-data.js');
        const specs=[['kmeans',lloyd],['mini-batch',stream],['bisecting',divisions],
                     ['mean-shift',modes],['affinity',exemplars],['ward',wardCuts],
                     ['birch',birchTrees],['optics',prefixes],['hdbscan',strengths],['spectral',partitions],
                     ['mds',stressMaps,mapChecks],['isomap',paths,mapChecks],
                     ['lle',localMaps,mapChecks],['tsne',islands,mapChecks],
                     ['pls',crossSvd,pairedChecks],['cca',canonical,pairedChecks],
                     ['multitask',groupFits,penaltyChecks],['elastic-cv',validations,penaltyChecks],
                     ['pursuit',pursuitFits,robustChecks],['lasso-lars',angleFits,robustChecks],
                     ['huber',huberFits,robustChecks],['ransac',consensusFits,robustChecks],
                     ['ridge',planes,validationChecks],['ridge-cv',deletedFits,validationChecks],
                     ['ridge-classifier',marginFits,validationChecks],['logistic-cv',logitFits,validationChecks],
                     ['quantile',durationFits,validationChecks],['sgd-regression',windFits,onlineChecks],
                     ['sgd-classifier',frontFits,onlineChecks],['one-class',supportFits,onlineChecks],
                     ['fastica',audioFits,onlineChecks],['factor-analysis',factorFits,onlineChecks],
                     ['nmf',noteFits,nmfChecks],['mini-batch-nmf',pickupFits,nmfChecks],
                     ['topic-mixtures',topicFits,topicChecks],['dictionary',brushFits,sparseChecks],
                     ['sparse-pca',thermalFits,sparseChecks],['quantile-map',parcelFits,marginalChecks],
                     ['power-map',rainFits,marginalChecks],['bins',contourFits,featureChecks],
                     ['splines',gateFits,featureChecks],['target-encoding',cafeFits,featureChecks],
                     ['select-fdr',fdrFits,fdrChecks],['weighted-dbscan',massFits,massChecks],
                     ['sigmoid-step',sigmoidFits,sigmoidChecks],
                     ['variance-layout',varianceFits,varianceChecks],
                     ['batch-loss',batchFits,batchChecks],['rfecv-step',rfecvFits,rfecvChecks],
                     ['blank-note',centeredFits,noteChecks],['repeat-sensor',sensorFits,sensorChecks],
                     ['signed-votes',voteFits,voteChecks],['fourth-row',fourthFits,fourthChecks],
                     ['rain-rule',rainFitsByCutoff,rainChecks]];
        let max=0;
        for(const [id,fits,checks=clusterChecks] of specs) {
            const model=models.find(m=>m.id===id);
            const [lo,hi,step]=model.range;
            if(Math.round((hi-lo)/step)+1!==fits.length) throw Error('slider size: '+id);
            const tolerance=id==='lle'?5.01e-7:1e-12;
            for(let i=0;i<fits.length;i++) {
                const field=model.build(id==='affinity'?hi-step*i:lo+step*i);
                const expected=fits[i].at(-1);
                checks.forEach((p,j)=>{
                     if(!Number.isFinite(field.height(...p)))throw Error('invalid height: '+id);
                     if(id==='signed-votes' && (field.winner(...p)!==fits[i][1][j] ||
                        field.height(...p)*4-2!==expected[j]))throw Error('wrong vote at '+i+' sample '+j);
                    const error=Math.abs(field.probe(...p)-expected[j])/tolerance;
                    if(!(error<=1))throw Error('probe mismatch: '+id+' setting '+i+' sample '+j);
                    max=Math.max(max,error);
                });
            }
        }
        return max;")?;
    ensure!(
        error.as_f64().is_some_and(|v| v <= 1.),
        "surface probes exceeded tolerance by a factor of {error}"
    );
    for width in [1280, 390] {
        check_viewer(&mut browser, width)?;
        let probes=browser.eval("const a=el('offset'), read=()=>el('projectionResult').value;
            a.value=10;el('svd').click(); const first=read();a.value=1;a.oninput();const next=read();
            el('pca').click();return [first,next,read()]")?;
        for (actual, expected) in probes.as_array().unwrap().iter().zip([
            "(10, 0) · error 3.00",
            "(0, 3) · error 1.00",
            "(1, 3) · error 0.00",
        ]) {
            ensure!(
                actual.as_str().is_some_and(|s| s.ends_with(expected)),
                "wrong reconstruction {actual}"
            );
        }
        let lessons: Vec<String> = serde_json::from_value(browser.eval(
            "
            const out=[];
            for(const button of document.querySelectorAll('.lessons button')) {
                button.click();
                if(button.getAttribute('aria-pressed')!=='true') throw Error('inactive lesson');
                for(const lang of ['rust','python']){
                    el(lang).click();
                    if(document.documentElement.scrollWidth>innerWidth || !el('sample').textContent)
                        throw Error('empty or overflowing '+button.textContent);
                    if(lang==='rust')out.push(el('sample').textContent);
                }
            }
            return out;",
        )?)?;
        ensure!(!lessons.is_empty(), "no lessons rendered");
        if snippets.is_empty() {
            snippets = lessons;
        } else {
            ensure!(lessons == snippets, "mobile snippets differ");
        }
    }
    check_motion(&mut browser)?;
    ensure!(
        browser.eval("return el('evidenceLink').href")? == format!("{url}reliability/"),
        "missing link to estimator evidence"
    );
    ensure!(
        browser.eval("return el('streamLink').href")? == format!("{url}streams/"),
        "missing link to streaming lesson"
    );
    check_benchmarks(&mut browser, &url)?;
    check_evidence(&mut browser, &url)?;
    check_streams(&mut browser, &url, site::SITE)?;
    check_books(&mut browser, &url)?;
    browser.call("Page.addScriptToEvaluateOnNewDocument",json!({"source":"
        const get=HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext=function(type,...opts){return type==='webgl2'?null:get.call(this,type,...opts)}"}))?;
    browser.open(&format!("{url}?static#models/knn"))?;
    let posters = browser.eval(
        "const menu=el('modelSelect'), poster=el('poster');
        if(menu.value!=='knn' || !el('modelValue').hidden || !el('playModel').hidden || !el('playPreview').hidden)
            throw Error('static preview controls');
        for(const option of menu.options){
            menu.value=option.value;
            menu.dispatchEvent(new Event('change'));
            await poster.decode();
            if(!poster.src.endsWith('/'+option.value+'.webp') || poster.src!==el('staticFigure').href
               || !poster.alt || poster.naturalWidth!==1080 || poster.naturalHeight!==732)
                throw Error('incorrect static preview for '+option.value);
        }
        return menu.options.length",
    )?;
    drop(browser);
    let code: String = snippets
        .iter()
        .enumerate()
        .map(|(i, rust)| {
            format!("mod lesson_{i} {{\n{rust}\n#[test] fn run() {{ main().unwrap(); }}\n}}\n")
        })
        .collect();
    super::external(&code, false, true)?;
    println!(
        "Verified {} Rust lessons, {} animated notebooks, paired benchmarks, 3D playback, downloads, {posters} WebP fallbacks and both layouts",
        snippets.len(),
        BOOKS.len()
    );
    Ok(())
}

pub fn live() -> Result<()> {
    let mut browser = Browser::launch()?;
    browser.resize(1280, 850, 1.)?;
    browser.open("https://dmoliveira.github.io/scikit-learn-in-rust/#models/kernel-pca")?;
    let ids = gallery(&mut browser)?;
    let local: serde_json::Value = serde_json::from_slice(&fs::read("docs/estimators.json")?)?;
    let deployed =
        browser.eval("return (await fetch('estimators.json',{cache:'no-store'})).json()")?;
    ensure!(
        deployed == local,
        "published inventory differs from local checkout"
    );
    for filename in [
        "index.html",
        "models.js",
        "playbook.js",
        "viewer.js",
        "style.css",
        "viewer.css",
        "highlight.js",
        "motion.js",
        "notebooks.css",
        "benchmarks/index.html",
        "benchmarks/report.json",
        "benchmarks/report.csv",
        "reliability/index.html",
        "reliability/style.css",
        "reliability/app.js",
        "reliability/evidence.json",
        "streaming-lesson.html",
        "streams/index.html",
        "streams/style.css",
        "streams/app.js",
        "streams/README.md",
        "streams/online.md",
        "streams/SCORES.md",
        "streams/timing-buffer.txt",
        "streams/timing-transport.txt",
        "streams/timing-rank.txt",
        "streams/timing-ap.txt",
        "streams/timing-log_loss.txt",
        "streams/timing-levels.txt",
        "streams/timing-summary.txt",
        "streams/timing-repeat.txt",
        "streams/timing-direct.txt",
        "streams/timing-direct-repeat.txt",
        "streams/timing-gaussian.txt",
        "streams/timing-likelihood.txt",
        "streams/timing-constant.txt",
        "streams/timing-varying.txt",
        "streams/timing-fields.txt",
        "streams/timing-errors.txt",
        "streams/timing-indexed.txt",
        "streams/timing-thresholds.txt",
        "streams/timing-reproduce.txt",
        "streams/checkpoints/README.md",
        "streams/checkpoints/CLOCKS.md",
        "streams/before.json",
        "streams/after.json",
        "streams/control.json",
        "streams/paired.json",
        "streams/scalar-before.json",
        "streams/scalar-after.json",
        "streams/scalar-control.json",
        "streams/scalar-paired.json",
        "streams/sparse-before.json",
        "streams/sparse-after.json",
        "streams/sparse-repeat-before.json",
        "streams/sparse-repeat-after.json",
        "streams/dense-before.json",
        "streams/dense-after.json",
        "streams/dense-control.json",
        "streams/dense-paired.json",
        "streams/borrowed-before.json",
        "streams/borrowed-after.json",
        "streams/borrowed-control.json",
        "streams/borrowed-paired.json",
        "streams/dense-sparse-before.json",
        "streams/dense-sparse-after.json",
        "streams/dense-sparse-repeat-before.json",
        "streams/dense-sparse-repeat-after.json",
        "streams/capture/manifest.json",
        "streams/capture/report.json",
        "streams/timeline.json",
        "streams/drift.json",
        "streams/drift-seeds.json",
        "streams/holdout.json",
        "streams/load-comparison.json",
        "streams/together/recording.json",
        "streams/together/a/report.json",
        "streams/together/b/report.json",
        "streams/together/c/report.json",
        "streams/paced/report.json",
        "streams/optimized/report.json",
        "streams/unpaced/report.json",
    ] {
        let deployed = browser.eval(&format!(
            "return (await fetch('{filename}',{{cache:'no-store'}})).text()"
        ))?;
        ensure!(
            deployed == fs::read_to_string(format!("docs/{filename}"))?,
            "published {filename} differs from checkout"
        );
    }
    for (id, _) in BOOKS {
        let deployed = browser.eval(&format!(
            "return (await fetch('notebooks/{id}.ipynb',{{cache:'no-store'}})).text()"
        ))?;
        ensure!(
            deployed == fs::read_to_string(format!("notebooks/{id}.ipynb"))?,
            "published {id} notebook differs from checkout"
        );
    }
    let count = browser.eval("return document.querySelectorAll('.lessons button').length")?;
    ensure!(
        browser.eval("return el('modelSelect').value")? == "kernel-pca",
        "kernel PCA deep link failed"
    );
    select(&mut browser, "kernel-ridge")?;
    ensure!(
        browser.eval("return el('modelResult').value.includes('0.454')")? == true,
        "unexpected ridge prediction"
    );
    check_streams(
        &mut browser,
        "https://dmoliveira.github.io/scikit-learn-in-rust/",
        "docs",
    )?;
    println!(
        "Published inventory, paired benchmarks, {} interactive models, {} notebooks and {count} lessons verified",
        ids.len(),
        BOOKS.len()
    );
    Ok(())
}
