import {trees,corrections,mean,rate,mse} from "./forest-data.js";
import {anchors,ridgeWeights,rings,axes,moons,diffusion,sigmoidFits,sigmoidChecks,sensorFits,sensorChecks} from "./kernel-data.js";
import {sensors,probes} from "./imputation-data.js";
import {checks,locations,posteriors} from "./uncertainty-data.js";
import {rateChecks,rates} from "./rate-data.js";
import {sketches} from "./projection-data.js";
import {sites,lloyd,stream,divisions,modes,exemplars,massFits,wardCuts,birchTrees,visitOrder,
        coreRadius,prefixes,arcSamples,strengths,orbit,partitions} from "./cluster-data.js";
import {stressMaps,trail,trailLength,paths,localMaps,islands} from "./manifold-data.js";
import {crossSvd,canonical} from "./paired-data.js";
import {groupFits,validations} from "./penalty-data.js";
import {atoms,pursuitFits,angleFits,readings,huberFits,stations,consensusFits} from "./robust-data.js";
import {planes,deletedFits,marginFits,logitFits,durationFits} from "./validation-data.js";
import {windFits,frontFits,normalSites,supportFits,audioFits,factorFits,batchChecks,batchFits} from "./online-data.js";
import {noteFits,pickupFits,topicFits} from "./nonnegative-data.js";
import {brushMarks,brushFits,thermalFits,noteChecks,centeredFits} from "./sparse-data.js";
import {parcelFits,rainScale} from "./marginal-data.js";
import {contourFits,gateCounts,reviews,cityMean,fdrFits,varianceChecks,varianceFits,rfecvChecks} from "./feature-data.js";

// Two-feature examples for the model lab. Surface coordinates are in [0,1]².
const sq = (x,z,[a,b]) => (x-a)**2 + (z-b)**2;
const fmt = n => n.toFixed(2);

function density(h) {
  const a = [.59,.28], b = [.34,.71];
  const f = (x,z) => (12*Math.exp(-sq(x,z,a)/(2*h*h)) + 7*Math.exp(-sq(x,z,b)/(2*h*h))) /
    (19 * 2*Math.PI*h*h);
  // For two isotropic kernels every mode lies on the line joining their centers.
  const line = Array.from({length:501}, (_,i) => a.map((v,j) => v + (b[j]-v)*i/500));
  const values = line.map(p => f(...p));
  const modes = line.filter((_,i) => values[i] > (values[i-1] ?? 0) && values[i] >= (values[i+1] ?? 0));
  const peak = Math.max(...values);
  return {
    height:(x,z) => f(x,z)/peak,
    pins:modes.map((p,i) => [...p,`MODE 0${i+1}`]),
    readout:`${modes.length} ${modes.length === 1 ? "mode" : "modes"} · peak density ${fmt(peak)}`
  };
}

function logistic(beta) {
  const p = (x,z) => 1 / (1 + Math.exp(-beta*(x-.6*z-.2)));
  return {
    height:p, pins:[[.62,.7,"P = 0.50"],[.75,.23,`P = ${fmt(p(.75,.23))}`]],
    readout:`P(class 1 | 0.75, 0.23) = ${p(.75,.23).toFixed(3)}`
  };
}

function ridge(alpha) {
  const [bias,[slope,cross]] = planes[Math.round(20*alpha)];
  const fit = (x,z) => bias+slope*x+cross*z;
  return {
    height:fit,probe:fit,pins:[[.5,.5,"MEAN"],[.9,.1,`FIT ${fmt(fit(.9,.1))}`]],
    readout:`Weights: (${fmt(slope)}, ${fmt(cross)})`
  };
}

function nearest(centers,x,z) {
  let label=0, d=Infinity;
  for(let i=0;i<centers.length;i++) {
    const next=sq(x,z,centers[i]);
    if(next<d) { label=i; d=next; }
  }
  return label;
}

// Annotate the outermost centers in the default camera's horizontal direction.
function ends(centers,label) {
  const order=centers.map(([x,z],i)=>[x-z,i]).sort(([a],[b])=>a-b);
  return [...new Set([order[0][1],order.at(-1)[1]])].map(i=>[...centers[i],label(i)]);
}

function kmeans(k) {
  const [centers,inertia] = lloyd[k-1];
  const probe=(x,z)=>nearest(centers,x,z);
  return {
    height:(x,z) => Math.sqrt(sq(x,z,centers[probe(x,z)])), dots:centers, pitch:.7, probe,
    pins:[[...centers[0],"CENTER 01"], ...(k>1 ? [[...centers[1],"CENTER 02"]] : [])],
    readout:`Training inertia: ${inertia.toFixed(3)}`
  };
}

function miniBatch(step) {
  const [centers,latest,inertia]=stream[step-1];
  const probe=(x,z)=>Math.sqrt(Math.min(sq(x,z,centers[0]),sq(x,z,centers[1])));
  return {
    height:(x,z)=>1/(1+35*probe(x,z)**2), probe, dots:latest, pitch:.54,
    pins:ends(centers,i=>`CENTER ${i+1}`),
    readout:`${step*latest.length} rows seen · latest batch RMS distance ${Math.sqrt(inertia/latest.length).toFixed(3)}`
  };
}

function bisect(k) {
  const [centers,tree,disagreements]=divisions[k-2];
  // Each split stores its two original centers, independent of later splits.
  function probe(x,z) {
    let node=tree[0];
    while(Array.isArray(node)) {
      const [left,a,b]=node;
      node=tree[left+Number(sq(x,z,b)<sq(x,z,a))];
    }
    return node;
  }
  return {
    height:(x,z)=>Math.sqrt(sq(x,z,centers[probe(x,z)])), probe, dots:centers, pitch:.69,
    pins:ends(centers,i=>`LEAF ${i}`),
    readout:`${disagreements} of 1,681 grid points route to a different leaf than the nearest center`
  };
}

function meanShift(h) {
  const [centers,steps]=modes[Math.round(50*h)-6];
  const probe=(x,z)=>sites.reduce((s,p)=>s+Math.max(0,1-sq(x,z,p)/(h*h)),0);
  const scale=Math.max(...centers.map(p=>probe(...p)));
  return {
    height:(x,z)=>probe(x,z)/scale, probe, dots:centers, pitch:.47,
    pins:ends(centers,i=>`MODE ${i+1}`),
    readout:`${centers.length} retained ${centers.length===1?"mode":"modes"} · longest climb ${steps} steps`
  };
}

function affinity(preference) {
  const [ids,steps]=exemplars[Math.round(-50*preference)-1];
  const centers=ids.map(i=>sites[i]);
  const probe=(x,z)=>nearest(centers,x,z);
  return {
    height:(x,z)=>Math.max(0,1+sq(x,z,centers[probe(x,z)])/preference),
    probe, dots:centers, pitch:.53, pins:ends(centers,i=>`ROW ${ids[i]+1}`),
    readout:`${centers.length} exemplars out of ${sites.length} rows · ${steps} message updates`
  };
}

function ward(k) {
  const [groups,loss]=wardCuts[k-1];
  const probe=(x,z)=>Math.min(...groups.map(g=>sq(x,z,g)*g[2]/(g[2]+1)));
  const centers=groups.map(([x,z])=>[x,z]);
  return {
    height:(x,z)=>1/(1+30*probe(x,z)), probe, dots:sites, pitch:.54,
    pins:ends(centers,i=>`${groups[i][2]} IN GROUP`),
    readout:`${sites.length-k} merges · within-group squared error ${loss.toFixed(3)}`
  };
}

function birch(radius) {
  const [centers,sizes,radii]=birchTrees[Math.round(radius*50)-1];
  const n=sizes.reduce((a,b)=>a+b,0);
  const probe=(x,z)=>centers.reduce((sum,c,i)=>{
    const variance=.004+radii[i]**2/2;
    return sum+sizes[i]*Math.exp(-sq(x,z,c)/(2*variance))/variance;
  },0)/(2*Math.PI*n);
  return {
    height:(x,z)=>probe(x,z)/5, probe, dots:centers, pitch:.46,
    pins:ends(centers,i=>`${sizes[i]} ROWS`),
    readout:`${n} readings → ${centers.length} summaries · largest radius ${Math.max(...radii).toFixed(3)}`
  };
}

function optics(count) {
  const active=visitOrder.slice(0,count);
  const probe=(x,z)=>Math.min(...active.map(i=>Math.max(coreRadius[i],Math.sqrt(sq(x,z,sites[i])))));
  const last=active.at(-1);
  return {
    height:(x,z)=>1/(1+21*probe(x,z)**2), probe, dots:active.map(i=>sites[i]), pitch:.55,
    pins:[[...sites[last],`STEP ${count}`]],
    readout:`${count} of ${prefixes.length} rows visited · newest core radius ${coreRadius[last].toFixed(3)}`
  };
}

function hdbscan(k) {
  const [centers,noise,weights]=strengths[k-2];
  const probe=(x,z)=>arcSamples.reduce((h,p,i)=>Math.max(h,weights[i]*Math.exp(-sq(x,z,p)/.009)),0);
  return {
    height:probe, probe, dots:arcSamples.filter((_,i)=>weights[i]>0), pitch:.7,
    pins:centers.length?ends(centers,i=>`MEDOID ${i+1}`):[],
    readout:`${centers.length} stable groups · ${noise} of ${arcSamples.length} observations marked as noise`
  };
}

function spectral(k) {
  const [ids,gap]=partitions[(k-5)/2];
  const probe=(x,z)=>ids.reduce((s,i)=>s+Math.exp(-sq(x,z,orbit[i])/.006),0);
  const outer=ids.filter(i=>i<60).length;
  return {
    height:(x,z)=>1-Math.exp(-.5*probe(x,z)), probe, dots:orbit, pitch:.67,
    pins:[[...orbit[0],"ANCHOR"],[...orbit[74],"INNER RING"]],
    readout:`Anchor group: ${outer}/60 outer · ${ids.length-outer}/28 inner · second eigenvalue ${gap.toFixed(3)}`
  };
}

function mds(step) {
  const [points,target,stress]=stressMaps[step-1];
  const rest=points.slice(1);
  const probe=(x,z)=>rest.reduce((loss,p,i)=>loss+(Math.sqrt(sq(x,z,p))-target[i+1])**2,0);
  return {
    height:(x,z)=>.05+.92*(1-Math.exp(-2.1*probe(x,z))), probe, dots:points, pitch:.68,
    pins:[[...points[0],"SITE A"],[...points[2],"SITE C"]],
    readout:`Total stress ${stress.toFixed(5)} · site A cost ${probe(...points[0]).toFixed(5)}`
  };
}

function isomap(k) {
  const [d,error]=paths[k-2];
  const probe=(x,z)=>trail.reduce((high,p,i)=>Math.max(high,(.18+.82*d[i]/trailLength)*Math.exp(-sq(x,z,p)/.012)),0);
  return {
    height:probe, probe, dots:trail, pitch:.69,
    pins:[[...trail[0],"START"],[...trail.at(-1),"FINISH"]],
    readout:`Shortest path ${d.at(-1).toFixed(3)} · 1D reconstruction error ${error.toFixed(4)}`
  };
}

function interpolate(grid,scale=1) {
  const n=Math.sqrt(grid.length)-1;
  return (x,z)=>{
    const u=Math.max(0,Math.min(n,x*n)), v=Math.max(0,Math.min(n,z*n));
    const i=Math.min(n-1,Math.floor(u)), j=Math.min(n-1,Math.floor(v));
    const row=b=>grid[b*(n+1)+i]*(1-u+i)+grid[b*(n+1)+i+1]*(u-i);
    return (row(j)*(1-v+j)+row(j+1)*(v-j))/scale;
  };
}

function localMap(k) {
  const [grid,error]=localMaps[k-3];
  const probe=interpolate(grid,1e6);
  return {
    height:probe,probe,dots:trail,pitch:.78,
    pins:[[...trail[0],"START"],[...trail.at(-1),"FINISH"]],
    readout:`${grid.length.toLocaleString("en-US")} query points · reconstruction error ${error.toExponential(2)}`
  };
}

function tsne(perplexity) {
  const [sites,score,loss]=islands[(perplexity-4)/2];
  const probe=(x,z)=>sites.reduce((s,p)=>s+Math.exp(-sq(x,z,p)/.011),0);
  return {
    height:(x,z)=>1-Math.exp(-.18*probe(x,z)),probe,dots:sites,pitch:.53,
    pins:ends(sites,i=>`ROW ${i+1}`),
    readout:`Trustworthiness at 5 neighbors ${score.toFixed(3)} · KL divergence ${loss.toFixed(3)}`
  };
}

// Each horizontal axis sweeps one unit vector through half a turn.
// Reversing either vector changes the sign, but not the height.
function paired(gain,correlation) {
  const data=correlation?canonical:crossSvd;
  const [xx,xy,yy,axes]=data[Math.round(10*gain)-6];
  const moment=([a,b,c,d],u,v,s,t)=>u*(a*s+b*t)+v*(c*s+d*t);
  function probe(x,z) {
    const u=Math.cos(Math.PI*x), v=Math.sin(Math.PI*x);
    const s=Math.cos(Math.PI*z), t=Math.sin(Math.PI*z);
    const cov=Math.abs(moment(xy,u,v,s,t));
    return correlation ? cov/Math.sqrt(moment(xx,u,v,u,v)*moment(yy,s,t,s,t)) : cov;
  }
  const label=x=>x<.5?"A":"B";
  const [x,,best]=axes[0];
  return {
    probe,height:(x,z)=>(probe(x,z)/best)**2,pitch:.58,
    pins:axes.map(([x,z,value])=>[x,z,`${label(x)} · ${fmt(value)}`]),
    readout:`First pair: signal ${label(x)} · ${correlation?"correlation":"covariance"} ${fmt(best)}`
  };
}

function knn(k) {
  const votes = (x,z) => sites.map((p,i) => [sq(x,z,p),i])
    .sort(([a],[b]) => a-b).slice(0,k).filter(([,i]) => i>=5 && i<10).length;
  return {
    height:(x,z) => votes(x,z)/k,
    pins:[sites[0],sites[5]].map(p => [...p,`VOTE ${votes(...p)}/${k}`]),
    readout:`At (0.61, 0.29): ${votes(...sites[5])} of ${k} vote for class 1`
  };
}

function lasso(alpha) {
  const loss = (a,b) => (a-.66)**2 + (b+.32)**2 + 2*alpha*(Math.abs(a)+Math.abs(b));
  const a = Math.max(0,.66-alpha), b = Math.min(0,alpha-.32);
  const min = loss(a,b);
  return {
    height:(x,z) => (loss(2*x-1,2*z-1)-min)/(loss(-1,1)-min), pitch:.76,
    pins:[[(a+1)/2,(b+1)/2,"MINIMUM"]],
    readout:`Optimal weights: (${fmt(a)}, ${fmt(b)})`
  };
}

function multitask(alpha) {
  const [[a,b]]=groupFits[4*alpha-1];
  const probe=(x,z)=>Math.max(0,Math.hypot(10*x-5,5-10*z)-alpha);
  const peak=probe(0,0);
  return {
    probe,height:(x,z)=>probe(x,z)/peak,pitch:.82,
    pins:[[.8,.1,`3, 4 → ${fmt(probe(.8,.1))}`],[.3,.6,`−2, −1 → ${fmt(probe(.3,.6))}`]],
    readout:`For (3, 4) · fitted slopes (${fmt(a)}, ${fmt(b)}) · length ${fmt(Math.hypot(a,b))}`
  };
}

function validation(noise) {
  const [grid,alpha,ratio]=validations[4*noise-1];
  const probe=interpolate(grid);
  const best=Math.min(...grid), spread=Math.max(...grid)-best;
  const x=(alpha-.005)/.8;
  return {
    probe,height:(x,z)=>(probe(x,z)-best)/spread,pitch:.76,
    pins:[[x,1-ratio,"LOWEST MSE"],[1,0,"L1 · α 0.805"]],
    readout:`α ${alpha.toFixed(3)} · L1 ratio ${ratio.toFixed(3)} · mean MSE ${best.toFixed(3)}`
  };
}

function pursuit(k) {
  const [ids,w,rmse]=pursuitFits[k-1];
  const probe=(x,z)=>ids.reduce((s,j,i)=>s+w[i]*Math.exp(-sq(x,z,atoms[j])/.027),0);
  const dots=ids.map(j=>atoms[j]);
  return {
    probe,height:(x,z)=>probe(x,z)/1.25,dots,pitch:.56,
    pins:dots.slice(0,2).map((p,i)=>[...p,`WEIGHT ${fmt(w[i])}`]),
    readout:`${k} of 8 bumps · training RMSE ${rmse.toFixed(4)}`
  };
}

function angle(alpha) {
  const [[a,b],best]=angleFits[Math.round(20*alpha)];
  const probe=(x,z)=>{
    const u=x-.7, v=2.5*z-.25;
    return .5*(5*u*u+4*u*v+v*v-2*u-1.6*v+1)+alpha*(Math.abs(u)+Math.abs(v));
  };
  const dots=angleFits.map(([[u,v]])=>[u+.7,(v+.25)/2.5]);
  return {
    probe,height:(x,z)=>1/(1+3.5*(probe(x,z)-best)),dots,pitch:.83,
    pins:[[a+.7,(b+.25)/2.5,"CURRENT FIT"]],
    readout:`Slopes (${fmt(a)}, ${fmt(b)}) · ${Math.abs(a)<1e-9?"first slope is zero":a>0?"first slope is positive":"first slope is negative"}`
  };
}

function huber(epsilon) {
  const [bias,[a,b,c],threshold,outside]=huberFits[Math.round(10*epsilon)-11];
  const fit=x=>{const t=2*x-1;return bias+t*(a+t*(b+t*c))};
  const probe=(x,z)=>Math.min(1,threshold/Math.abs(z-fit(x)));
  return {
    probe,height:probe,dots:readings,pitch:.71,
    pins:[[.2,.91,`WEIGHT ${fmt(probe(.2,.91))}`],[.76,fit(.76),"FULL WEIGHT"]],
    readout:`${outside} of ${readings.length} residuals clipped · cutoff ${threshold.toFixed(3)}`
  };
}

function consensus(threshold) {
  const [slope,offset,count,trials]=consensusFits[Math.round(threshold/.03)-1];
  const probe=(x,z)=>stations.reduce((n,[u,y])=>n+Number(Math.abs((2*x-1)*u+(2*z-1)-y)<=threshold),0);
  const x=(slope+1)/2,z=(offset+1)/2;
  return {
    probe,height:(x,z)=>probe(x,z)/28,pitch:.69,
    pins:[[x,z,`REFIT · ${probe(x,z)}`],[.175,.73,`RIVAL · ${probe(.175,.73)}`]],
    readout:`${count} of ${stations.length} in the winning set · ${trials} trials · refitted slope ${fmt(slope)}`
  };
}

function deleted(spike) {
  const [grid,best,alpha,rmse]=deletedFits[Math.round(4*spike)];
  const probe=interpolate(grid), peak=Math.max(...grid);
  const dots=Array.from({length:17},(_,i)=>[i/16,best/16]);
  return {
    probe,height:(x,z)=>probe(x,z)/peak,pitch:.67,dots,
    pins:[[13/16,best/16,"ROW 14"],[2/16,best/16,"BEST α"]],
    readout:`α ${alpha.toPrecision(3)} · held-out RMSE ${rmse.toFixed(3)} · row 14 error ${fmt(probe(13/16,best/16))}`
  };
}

function margin(weight) {
  const [bias,slope,count]=marginFits[Math.round(4*weight)-2];
  const probe=(x,z)=>bias+slope*((2*x-1)**2+(2*z-1)**2);
  const radius=Math.sqrt(-bias/slope)/2;
  const dots=Array.from({length:64},(_,i)=>{
    const a=i*Math.PI/32;
    return [.5+radius*Math.cos(a),.5+radius*Math.sin(a)];
  });
  return {
    probe,height:(x,z)=>.5+.47*Math.tanh(2*probe(x,z)),dots,pitch:.79,
    pins:[[...dots[24],"SCORE 0"],[.5,.5,`+${fmt(bias)}`]],
    readout:`${count} of 81 predicted positive · radius ${fmt(radius)} · center score ${fmt(bias)}`
  };
}

function logitPath(flips) {
  const [bias,[a,b,c],alpha,loss]=logitFits[flips];
  const probe=(x,z)=>{
    const u=2*x-1,v=2*z-1;
    return 1/(1+Math.exp(-(bias+a*u+b*v+c*u*v)));
  };
  return {
    height:probe,probe,pitch:.7,
    pins:[[.18,.22],[.82,.22]].map(([x,z])=>[x,z,`P = ${fmt(probe(x,z))}`]),
    readout:`Selected α ${alpha} · mean validation log loss ${loss.toFixed(3)}`
  };
}

function duration(q) {
  const [bias,[a,b,c,d],covered]=durationFits[Math.round(q*20)-2];
  const probe=(x,z)=>{
    const peak=(u,v)=>Math.exp(-((x-u)**2/.019+(z-v)**2/.052));
    return bias+a*x+b*z+c*peak(.28,.67)+d*peak(.72,.32);
  };
  const pins=[[.28,.67,"AM"],[.72,.32,"PM"]].map(([x,z,t])=>[x,z,`${t} ${probe(x,z).toFixed(1)} MIN`]);
  return {
    probe,height:(x,z)=>(probe(x,z)-8)/32,pins,pitch:.58,
    readout:`${covered} of 507 trips at or below forecast · ${(100*covered/507).toFixed(1)}% observed`
  };
}

const turn = 2*Math.PI;

function wind(batch) {
  const [bias,[a,b,c],error]=windFits[batch-1];
  const probe=(x,z)=>bias+a*Math.sin(turn*x)+b*Math.cos(turn*z)+c*Math.sin(turn*(x+z));
  return {
    probe,height:(x,z)=>.5+.45*probe(x,z),pitch:.55,
    pins:[[.22,.74,"WEST"],[.75,.28,"EAST"]].map(([x,z,t])=>[x,z,`${t} ${fmt(probe(x,z))}`]),
    readout:`${batch*25} readings · ${batch<9?"before":"after"} reversal · map RMSE ${error.toFixed(3)}`
  };
}

function front(epoch) {
  const [bias,[a,b,c],count]=frontFits[epoch-1];
  const drift=z=>bias+b*Math.cos(turn*z)+c*Math.sin(2*turn*z);
  const probe=(x,z)=>1/(1+Math.exp(-a*(2*x-1)-drift(z)));
  const dots=Array.from({length:48},(_,i)=>[(1-drift(i/47)/a)/2,i/47])
    .filter(([x])=>x>=0 && x<=1);
  return {
    height:probe,probe,dots,pitch:.85,
    pins:[[.17,.53],[.78,.32]].map(([x,z])=>[x,z,`P = ${fmt(probe(x,z))}`]),
    readout:`${epoch*121} updates · ${count} of 121 training labels correct · dots mark P = 0.50`
  };
}

function support(nu) {
  const [offset,weights,count]=supportFits[Math.round(20*nu)-1];
  const probe=rbf([[.26,.66],[.72,.34]],weights,18,offset);
  const pins=[[.26,.66],[.91,.14]].map(([x,z])=>[x,z,`S ${fmt(probe(x,z))}`]);
  return {
    probe,height:(x,z)=>.5+.48*Math.tanh(9*probe(x,z)),dots:normalSites,pins,pitch:.58,
    readout:`${count} of 80 outside · fitted offset ${offset.toFixed(3)} · negative scores flag outliers`
  };
}

function separate(percent) {
  const [bias,[a,b],bleed]=audioFits[percent/5];
  const probe=(x,z)=>{
    const first=Math.sin(turn*x)+.28*Math.sin(2*turn*x);
    const second=Math.tanh(2*Math.cos(turn*z));
    return bias+a*(first+.88*second)+b*(.35*first+1.2*second);
  };
  return {
    probe,height:(x,z)=>.5+.23*probe(x,z),pitch:.57,
    pins:[[.18,.82,"VOICE A"],[.76,.18,"MIX"]],
    readout:`Track B amplitude ${Math.abs(bleed).toFixed(3)} · microphone weights ${fmt(a)} and ${fmt(b)}`
  };
}

function instruments(noise) {
  const [[a,b,c],r,variance]=factorFits[Math.round(10*noise)-2];
  const probe=(x,z)=>{
    const u=6*x-3,v=6*z-3;
    return Math.exp(-.5*(a*u*u+2*b*u*v+c*v*v));
  };
  return {
    height:probe,probe,pitch:.65,
    pins:[[.33,.33,"AGREE"],[.76,.24,"DISAGREE"]],
    readout:`Fitted correlation ${r.toFixed(3)} · estimated noise variance ${variance.toFixed(3)}`
  };
}

function notes(k) {
  const [weights,spectra,error]=noteFits[k-1];
  // Interpolate each activation along time and each spectrum along
  // frequency. Their sum of products is the reconstructed surface.
  const sample=(row,t)=>{
    const u=Math.max(0,Math.min(row.length-1,t*(row.length-1)));
    const i=Math.min(row.length-2,Math.floor(u));
    return row[i]*(1-u+i)+row[i+1]*(u-i);
  };
  const tracks=spectra.map((_,j)=>weights.map(row=>row[j]));
  const probe=(t,f)=>spectra.reduce((s,row,j)=>s+sample(tracks[j],t)*sample(row,f),0);
  return {
    height:probe,probe,pitch:.62,
    pins:[[.22,.72,"TREBLE"],[.75,.22,"BASS"]],
    readout:`Relative error ${(100*error).toFixed(2)}% · ${k*130} factor values for 4,225 cells`
  };
}

function pickups(memory) {
  const [a,b]=pickupFits[Math.round(20*memory)];
  const station=(x,z)=>1+90*Math.exp(-34*sq(x,z,[.25,.6875]))+46*Math.exp(-54*sq(x,z,[.3,.28]));
  const probe=(x,z)=>a*station(x,z)+b*station(1-x,1-z);
  return {
    probe,height:(x,z)=>probe(x,z)/91,pitch:.61,
    pins:[[.25,.6875,"STATION"],[.75,.3125,"CAMPUS"]],
    readout:`Estimated pickups · station ${probe(.25,.6875).toFixed(1)} · campus ${probe(.75,.3125).toFixed(1)}`
  };
}

function topics(alpha) {
  const [grid]=topicFits[Math.round(20*alpha)-1];
  const music=interpolate(grid);
  const probe=(x,z)=>{
    const p=music(x,z);
    return -p*Math.log2(p)-(1-p)*Math.log2(1-p);
  };
  const single=music(1/16,0);
  return {
    height:probe,probe,pitch:.76,
    pins:[[.125,.75,"SPACE"],[.75,.125,"MUSIC"]],
    readout:`One “guitar” · ${(100*single).toFixed(1)}% music · ${(100*(1-single)).toFixed(1)}% space`
  };
}

function brushwork(budget) {
  const [weights,rmse]=brushFits[budget-1];
  const pixels=brushMarks[0].map((_,i)=>weights.reduce((s,w,j)=>s+w*brushMarks[j][i],0));
  const probe=interpolate(pixels);
  return {
    probe,height:probe,pitch:.73,
    pins:[[.125,.625,"RING"],[.72,.28,"SPOT"]],
    readout:`${budget} of 5 patterns · pixel RMSE ${rmse.toFixed(4)}`
  };
}

function thermal(alpha) {
  const [entries,rmse]=thermalFits[Math.round(alpha*5)];
  const grid=new Array(33*33).fill(0);
  for (const [i,value] of entries) grid[i]=value;
  const probe=interpolate(grid), peak=Math.max(...grid)||1;
  return {
    probe,height:(x,z)=>probe(x,z)/peak,pitch:.64,
    pins:[[.25,.625,"WEST VENT"],[.72,.28,"EAST VENT"]],
    readout:`${entries.length} of 1,089 sensors retained · reconstruction RMSE ${rmse.toFixed(3)} °C`
  };
}

function parcelRanks(k) {
  const [mass,distance,[a,b]]=parcelFits[k-2];
  // Each feature has distinct landmarks in this training set.
  const rank=(q,x)=>{
    let i=1;
    while (i<k-1 && q[i]<x) i++;
    return (i-1+(x-q[i-1])/(q[i]-q[i-1]))/(k-1);
  };
  const probe=(x,z)=>Math.exp(-14*((rank(mass,10*x)-.5)**2+(rank(distance,60*z)-.5)**2));
  return {
    probe,height:probe,pitch:.7,
    pins:[[a/10,b/60,"MEDIANS"],[.6,.2,"TEST"]],
    readout:`6 kg, 12 km · weight rank ${Math.round(100*rank(mass,6))}% · distance rank ${Math.round(100*rank(distance,12))}%`
  };
}

function rainfall(percent) {
  const [lambda,peak,top]=rainScale, w=percent/100;
  const probe=(x,z)=>{
    const storm=3.6*Math.exp(-54*sq(x,z,[.31,.67]));
    const front=1.72*Math.exp(-43*(x-.72-.09*Math.sin(8*z))**2-6*(z-.35)**2);
    const log=storm+front+.1*(1+Math.cos(8*x+5*z));
    const transformed=lambda===0?log:Math.expm1(lambda*log)/lambda;
    return (1-w)*Math.expm1(log)/(peak-1)+w*transformed/top;
  };
  return {
    probe,height:probe,pitch:.67,
    pins:[[.31,.67,"STORM"],[.78,.29,"FRONT"]],
    readout:`Fitted λ ${lambda.toFixed(3)} · front height ${(100*probe(.78,.29)).toFixed(1)}% of peak`
  };
}

function contours(k) {
  const [edges,mae]=contourFits[k-2];
  const probe=(x,z)=>{
    const h=1000*(.29*Math.exp(-26*(z-.82+.63*x)**2)+.68*Math.exp(-29*sq(x,z,[.29,.65]))
                  +.46*Math.exp(-38*sq(x,z,[.74,.33])));
    let i=0;
    while(i<edges.length-2 && h>=edges[i+1]) i++;
    return (edges[i]+edges[i+1])/2000;
  };
  return {
    height:probe,probe,pitch:.69,
    pins:[[.29,.65,"SUMMIT"],[.53,.48,"PASS"]],
    readout:`${k} elevation bands · mean absolute error ${mae.toFixed(1)} m`
  };
}

// On a uniform grid the Cox–de Boor recurrence only needs the fractional
// position in the current interval. Shift to center the same rush hours.
function clockBasis(t,n,d) {
  const u=t*n+(1-d)/2, start=Math.floor(u), f=u-start;
  let weights=[1];
  for(let r=1;r<=d;r++) {
    const next=new Array(r+1).fill(0);
    weights.forEach((w,i)=>{
      next[i]+=w*(1+i-f)/r;
      next[i+1]+=w*(r-1-i+f)/r;
    });
    weights=next;
  }
  return weights.map((w,i)=>[(start+i+n)%n,w]);
}

function rushHours(d) {
  const probe=(x,z)=>{
    const hours=clockBasis(x,12,d), days=clockBasis(z,7,d);
    let riders=0;
    for(const [j,b] of days) for(const [i,a] of hours) riders+=a*b*gateCounts[j][i];
    return riders/1000;
  };
  return {
    height:probe,probe,pitch:.73,
    pins:[[4/12,2/7,"WED 08:00"],[6/12,5/7,"SAT 12:00"]],
    readout:`Wednesday 08:00 · ${Math.round(1000*probe(4/12,2/7))} riders · Saturday noon · ${Math.round(1000*probe(6/12,5/7))}`
  };
}

function cafeScores(prior) {
  const grid=reviews.map(([count,total])=>((total+prior*cityMean)/(count+prior)-1)/4);
  const probe=interpolate(grid);
  const stars=(x,z)=>(1+4*probe(x,z)).toFixed(2);
  return {
    height:probe,probe,pitch:.69,
    pins:[[3/16,10/16,"1 REVIEW"],[12/16,5/16,"60 REVIEWS"]],
    readout:`1 review · ${stars(3/16,10/16)} stars · 60 reviews · ${stars(12/16,5/16)} stars`
  };
}

function discoveries(percent) {
  const [cuts,grid]=fdrFits[percent];
  // Each bin ends at one inclusive rank cutoff. Rust evaluated the
  // 36 bin pairs, including the sixth bin beyond all five cutoffs.
  const bin=u=>{
    let i=0;
    while(i<5 && u/20>cuts[i]) i++;
    return i;
  };
  const probe=(x,z)=>grid[6*bin(x)+bin(z)];
  const both=probe(.36,.36), moved=probe(.36,.86);
  return {
    probe,height:(x,z)=>probe(x,z)/5,pitch:.68,
    pins:[[.36,.36,`PAIR: ${both} KEPT`],[.36,.86,`S3 UP: ${moved} KEPT`]],
    readout:`Raise S3 from 0.018 to 0.043 · ${both} → ${moved} of 5 kept`
  };
}

function dbscan(eps) {
  const rows = [...sites,[.07,.08]];
  const near = (x,z) => rows.filter(p => sq(x,z,p) <= eps*eps).length;
  const core = rows.filter(p => near(...p)>=4);
  const noise = rows.filter(([x,z]) => !core.some(p => sq(x,z,p)<=eps*eps));
  const peak = Math.max(...rows.map(p => near(...p)));
  const top = rows.find(p => near(...p) === peak);
  return {
    height:(x,z) => near(x,z)/Math.max(peak,8), dots:core, pitch:.58,
    pins:[[...top,`${peak} NEARBY`], ...(noise.includes(rows.at(-1)) ? [[.07,.08,"NOISE"]] : [])],
    readout:`${core.length} core · ${rows.length-core.length-noise.length} border · ${noise.length} noise`
  };
}

function weightedDbscan(position) {
  const [core,labels] = massFits[Math.round(4*position)];
  const probe = (x,z) => {
    const u = 8*x-1.5, v = 8*z-4;
    const near = a => (u-a)**2 + v*v <= 1;
    return 2*near(0) + near(1) - 3*near(position);
  };
  const dots = [0,1,position].map(x => [(x+1.5)/8,.5]);
  const role = i => core.includes(i) ? "core" : labels[i]===-1 ? "noise" : "border";
  const pins = [[...dots[0],`0: ${role(0).toUpperCase()}`]];
  if (position>0) pins.push([...dots[2],"WEIGHT −3"]);
  return {
    probe,height:(x,z)=>(probe(x,z)+3)/6,dots,pins,pitch:.7,
    readout:[0,1].map(i=>`At ${i}: sum ${probe(...dots[i])} · ${role(i)}`).join("  /  ")
  };
}

function tree(depth) {
  // The eight training targets from the lesson. For this grid the best
  // splits are x = 1/2, then z = 1/2, then x = 1/4 or 3/4.
  const base = [0,.16,.52,.68];
  function height(x,z) {
    const half = x<=.5 ? 0 : 2;
    const col = half + Number(x > (half===0 ? .25 : .75));
    const rowMean = depth<3 ? (base[half]+base[half+1])/2 : base[col];
    return rowMean + (depth===1 ? .16 : z<=.5 ? .32 : 0);
  }
  const pins = [[.125,.75],[.875,.25]].map(([x,z]) => [x,z,`FIT ${fmt(height(x,z))}`]);
  return {height,pins,pitch:.52,readout:`${2**depth} leaves · prediction at (0.8, 0.3): ${fmt(height(.8,.3))}`};
}

function ensemble(stages,count,base,weight) {
  // On this 8×8 grid every possible threshold is a multiple of 1/16.
  // Cache the 256 regions once per slider change, including left-closed ties.
  const values = Float64Array.from({length:256}, (_,i) => {
    const point = [(i%16+.5)/16,(Math.floor(i/16)+.5)/16];
    let y = base;
    for (let j=0;j<count;j++) {
      const tree = stages[j];
      let id = 0;
      while (Array.isArray(tree[id])) {
        const [feature,threshold,right] = tree[id];
        id = point[feature]<=threshold ? id+1 : right;
      }
      y += weight*tree[id];
    }
    return y;
  });
  const cell = v => Math.max(0, Math.min(15,Math.ceil(16*Math.fround(v))-1));
  const height = (x,z) => values[cell(x)+16*cell(z)];
  const pins = [[.18,.72],[.8,.3]].map(([x,z]) => [x,z,`FIT ${fmt(height(x,z))}`]);
  return {height,pins,pitch:.51};
}

function forest(count) {
  const field = ensemble(trees,count,0,1/count);
  return {...field,readout:`Mean prediction at (0.8, 0.3): ${field.height(.8,.3).toFixed(3)}`};
}

function boosting(count) {
  const field = ensemble(corrections,count,mean,rate);
  return {...field,readout:`At (0.8, 0.3): ${field.height(.8,.3).toFixed(3)} · training MSE ${mse[count-1].toFixed(4)}`};
}

function lof(k) {
  // Training neighborhoods leave the observation out. A new query can
  // match a training point exactly and still counts it as a neighbor.
  const nearest = (x,z,skip=-1) => sites.map((p,i)=>[i,Math.sqrt(sq(x,z,p))])
    .filter(([i])=>i!==skip).sort((a,b)=>a[1]-b[1] || a[0]-b[0]).slice(0,k);
  const training = sites.map(([x,z],i)=>nearest(x,z,i));
  const kth = training.map(row=>row.at(-1)[1]);
  const density = row => 1/(1e-10+row.reduce((s,[i,d])=>s+Math.max(d,kth[i])/k,0));
  const local = training.map(density);
  const factor = (x,z) => {
    const row = nearest(x,z);
    return row.reduce((s,[i])=>s+local[i],0)/(k*density(row));
  };
  const probe = factor(.07,.08);
  const pins = [[.07,.08],[.22,.66]].map(([x,z])=>[x,z,`LOF ${fmt(factor(x,z))}`]);
  return {
    height:(x,z)=>1/(1+(1.5/factor(x,z))**2), pins, dots:sites, pitch:.63,
    readout:`At (0.07, 0.08): ${fmt(probe)} · ${probe>1.5 ? "outlier" : "inlier"}`
  };
}

function shrinkage(alpha) {
  const dots = [[.20,.25],[.28,.21],[.38,.47],[.48,.39],
                [.52,.61],[.62,.53],[.72,.79],[.80,.75]];
  // Population covariance of these eight observations, centered at (.5,.5).
  const moment = (i,j) => dots.reduce((s,p)=>s+(p[i]-.5)*(p[j]-.5),0)/dots.length;
  const target = (moment(0,0)+moment(1,1))/2;
  const a = (1-alpha)*moment(0,0)+alpha*target;
  const b = (1-alpha)*moment(0,1);
  const c = (1-alpha)*moment(1,1)+alpha*target;
  // Evaluate the quadratic form with the inverse of the 2×2 covariance.
  function d2(x,z) {
    x -= .5; z -= .5;
    return (c*x*x-2*b*x*z+a*z*z)/(a*c-b*b);
  }
  return {
    height:(x,z)=>Math.exp(-d2(x,z)/2), dots, pitch:.64,
    pins:[[.7,.7],[.7,.3]].map(([x,z])=>[x,z,`D² ${fmt(d2(x,z))}`]),
    readout:`Squared distances: ${fmt(d2(.7,.7))} and ${fmt(d2(.7,.3))}`
  };
}

function qda(reg) {
  const positive = [[.125,.25],[.25,.125],[.375,.4375],[.625,.5625],[.75,.875],[.875,.75]];
  const dots = [...positive.map(([x,z])=>[x,1-z]), ...positive];
  const moment = (i,j) => positive.reduce((s,p)=>s+(p[i]-.5)*(p[j]-.5),0)/positive.length;
  const a = (1-reg)*moment(0,0)+reg, c = (1-reg)*moment(1,1)+reg;
  const b = (1-reg)*moment(0,1);
  // Equal means, determinants and priors: only the cross term survives.
  const p = (x,z) => 1/(1+Math.exp(-2*b*(x-.5)*(z-.5)/(a*c-b*b)));
  return {
    height:p, dots, pitch:.62,
    pins:[[.7,.7],[.7,.3]].map(([x,z])=>[x,z,`P = ${fmt(p(x,z))}`]),
    readout:`Class 1 probability: ${fmt(p(.7,.7))} and ${fmt(p(.7,.3))}`
  };
}

// Rust re-fits each gamma at build time. The viewer only evaluates the
// learned expansion, so changing mesh density never changes the predictions.
function rbf(points,weights,gamma,offset=0) {
  return (x,z) => {
    let y = -offset;
    for (let i=0;i<points.length;i++) y += weights[i]*Math.exp(-gamma*sq(x,z,points[i]));
    return y;
  };
}

function kernelRidge(gamma) {
  const height = rbf(anchors,ridgeWeights[gamma-1],gamma);
  return {
    height, dots:anchors, pitch:.59,
    pins:[[.55,.65,"TEST"],[.47,.41,"FIT"]].map(([x,z,s])=>[x,z,`${s} ${fmt(height(x,z))}`]),
    readout:`Prediction at (0.55, 0.65): ${height(.55,.65).toFixed(3)} · α = 0.05`
  };
}

function batchLoss(rate) {
  const [residual] = batchFits[Math.round(rate*20)-1];
  function probe(u,v) {
    const first=1+4*u, last=1+4*v, mean=(first+3)/2;
    const start=residual+rate*((1-rate)*mean+last);
    const next=start+rate*(mean-start);
    return ((start-first)**2+(start-3)**2+(next-last)**2)/6;
  }
  const dots=batchChecks.slice(0,2);
  return {
    probe,height:(x,z)=>probe(x,z)/7,pitch:.64,dots,
    pins:dots.map(([x,z],i)=>[x,z,`${i?"5 3 1":"1 3 5"} · ${probe(x,z).toFixed(2)}`]),
    readout:`Epoch 2 loss · 1, 3, 5: ${probe(0,1).toFixed(3)} · 5, 3, 1: ${probe(1,0).toFixed(3)}`
  };
}

function rfecvStep(alpha) {
  // The 24 training rows have orthogonal columns. The slope on C in
  // training is −1/3 of its held-out slope before Ridge shrinkage.
  const t=24/(24+alpha);
  function probe(x,z) {
    const b=1.2+1.6*x, d=3*z;
    const dropB=(1-(1-t)**2)*b*b, keepC=((1+t/3)**2-1)*d*d;
    return Math.min(dropB,keepC)/(9+b*b+d*d);
  }
  const dots=rfecvChecks.slice(0,2);
  return {
    probe,height:(x,z)=>probe(x,z)/.29,pitch:.68,dots,
    pins:dots.map(([x,z])=>[x,z,`d=${3*z} · ${probe(x,z).toFixed(3)}`]),
    readout:`R² lost at B = 2 · mild reversal: ${probe(.5,1/3).toFixed(3)} · strong: ${probe(.5,1).toFixed(3)}`
  };
}

function blankNote(extra) {
  const [[a,b],[u,v],score]=centeredFits[extra];
  // The discarded direction is perpendicular to the retained unit axis.
  const probe=(x,z)=>((4*x-a)*v-(3*z-b)*u)**2;
  const dots=noteChecks.slice(0,4);
  return {
    probe,height:(x,z)=>probe(x,z)/12,pitch:.68,dots,
    pins:dots.slice(0,2).map(([x,z],i)=>[x,z,`${i?"BOTH":"BLANK"} · ${fmt(probe(x,z))}`]),
    readout:`Blank score ${score.toFixed(3)} · squared error ${fmt(probe(0,0))} · training mean (${fmt(a)}, ${fmt(b)})`
  };
}

function repeatSensor(n) {
  const [mean]=sensorFits[n-1];
  // At a repeated site the weights sum to n/(1+n). The variance
  // correction multiplies that sum by the squared RBF similarity.
  const probe=(x,z)=>Math.sqrt(1-mean*Math.exp(-16*((x-.5)**2+(z-.5)**2)));
  const dots=sensorChecks.slice(0,2);
  return {
    probe,height:probe,pitch:.77,dots,
    pins:dots.map(([x,z],i)=>[x,z,`${i?"AWAY":"HERE"} · ${probe(x,z).toFixed(3)}`]),
    readout:`Signal at the sensor: ${mean.toFixed(3)} ± ${probe(.5,.5).toFixed(3)} · std two units away: ${probe(1,.5).toFixed(3)}`
  };
}

function signedVotes(middle) {
  const scores=(x,z)=>[4*x-2,middle,4*z-2];
  const probe=(x,z)=>Math.max(...scores(x,z));
  const winner=(x,z)=>scores(x,z).indexOf(probe(x,z));
  const bin=(x,z)=>[7,12,41][winner(x,z)];
  const dots=[[.25,0],[.125,.875]];
  return {
    probe,winner,height:(x,z)=>(probe(x,z)+2)/4,pitch:.71,dots,
    pins:dots.map(([x,z],i)=>[x,z,`${i?"Q":"P"} · BIN ${bin(x,z)}`]),
    readout:`P (−1, −2) → bin ${bin(.25,0)} · Q (−1.5, +1.5) → bin ${bin(.125,.875)}`
  };
}

function fourthRow(rate) {
  // A row on the cut goes left. Only the two-by-two partition may split.
  const probe=(query,position)=>position<=.5 ? 3 : 3+rate*(query<=.5 ? -3 : 6);
  const dots=[[.25,.75],[.75,.75]];
  return {
    probe,height:(x,z)=>probe(x,z)/9,pitch:.66,dots,
    pins:dots.map(([x,z],i)=>[x,z,`${i?"RIGHT":"LEFT"} · ${fmt(probe(x,z))}`]),
    readout:`No split: 3.00 · Two rows per leaf: ${fmt(probe(.25,.75))} and ${fmt(probe(.75,.75))}`
  };
}

function rainRule(alpha) {
  // Both classes have two observations and the same prior. The first
  // wet day always contributes one hit, even when the cutoff moves.
  const probe=(x,z)=>{
    const cut=2.5*x, hit=3*z>cut;
    const wet=1+Number(1>cut), dry=Number(2>cut);
    const score=count=>(hit ? count : 2-count)+alpha;
    return score(wet)/(score(wet)+score(dry));
  };
  const dots=[[.8,.92],[.8,.25]];
  const pct=(x,z)=>(100*probe(x,z)).toFixed(1)+"%";
  return {
    probe,height:probe,pitch:.72,dots,
    pins:dots.map(([x,z],i)=>[x,z,`${i?"MISS":"HIT"} · ${pct(x,z)}`]),
    readout:`At cutoff 2 · Rain after a hit: ${pct(...dots[0])} · after a miss: ${pct(...dots[1])}`
  };
}

function varianceLayout(thousands) {
  const [center,variance,kept]=varianceFits[thousands/5-1];
  const probe=(x,z)=>(2*z-1)**2+(kept ? (x-center)**2 : 0);
  const dots=varianceChecks.slice(0,2);
  return {
    probe,height:(x,z)=>probe(x,z)/2,pitch:.67,dots,
    pins:dots.map(([x,z],i)=>[x,z,`${i?"Q":"P"} ${probe(x,z).toFixed(3)}`]),
    readout:`A variance ${variance.toFixed(4)} · ${kept?"keep A and B":"keep only B"}`
  };
}

function sigmoidStep(setting) {
  const [d,[a,b],offset]=sigmoidFits[Math.round(10*setting)];
  function probe(x,z) {
    const u=3*x-.5, v=3*z-.5;
    return a*Math.tanh(u)+b*Math.tanh(.5*(u+d*v))-offset;
  }
  return {
    probe,height:(x,z)=>.5+.46*Math.tanh(3*probe(x,z)),pitch:.72,
    dots:[[2.5/3,.5/3],[.5,(d+.5)/3]],
    pins:sigmoidChecks.slice(0,2).map(([x,z],i)=>[x,z,`${i?"Q":"P"} ${probe(x,z).toFixed(3)}`]),
    readout:`Weight on A: ${(100*a).toFixed(1)}% · B: ${(100*b).toFixed(1)}% · positive scores are inside`
  };
}

function kernelPCA(gamma) {
  const [offset,weights] = axes[gamma-1];
  const score = rbf(rings,weights,gamma,offset);
  const gap = rings.reduce((s,p,i)=>s+(i<8 ? 1 : -1)*score(...p)/8,0);
  return {
    height:(x,z)=>.5+score(x,z)/1.5, dots:rings, pitch:.71,
    pins:[rings[4],rings[8]].map(([x,z])=>[x,z,`PC1 ${fmt(score(x,z))}`]),
    readout:`Gap between mean scores of the two rings: ${Math.abs(gap).toFixed(3)}`
  };
}

function labelSpreading(gamma) {
  const [iterations,p] = diffusion[gamma/5-1];
  function height(x,z) {
    let mass = 0, vote = 0;
    for (let i=0; i<moons.length; i++) {
      const w = Math.exp(-gamma*sq(x,z,moons[i]));
      mass += w;
      vote += w*p[i];
    }
    return vote/mass;
  }
  return {
    height, dots:moons, pitch:.88,
    pins:[[...moons[0],"SEED 0"],[...moons[13],"SEED 1"]],
    readout:`P(class 1) at (0.61, 0.42): ${height(.61,.42).toFixed(3)} · ${iterations} iterations`
  };
}

function imputation(k) {
  // Only the first two coordinates can overlap. The common factor sqrt(3)
  // cancels in inverse-distance weighting, so rank by RMS difference.
  function height(x,z) {
    const donors = sensors.map(([a,b,y]) => [
      b===null ? Math.abs(x-a) : Math.sqrt(((x-a)**2+(z-b)**2)/2),y
    ]).sort(([a],[b])=>a-b);
    let sum=0, mass=0;
    for (let j=0; j<k; j++) {
      const [d,y] = donors[j];
      const w = d===0 ? 1 : donors[0][0]/d;
      sum += w*y;
      mass += w;
    }
    return sum/mass;
  }
  const test = height(...probes[0]);
  return {
    height, dots:sensors.filter(([,b])=>b!==null), pitch:.72,
    pins:[[...probes[1],"X ONLY"],[...probes[0],`FILL ${fmt(test)}`]],
    readout:`Missing value at (0.72, 0.69): ${test.toFixed(3)} · 7 donors`
  };
}

function bayesianRidge(pairs) {
  const [[noise,a,b,c]] = posteriors[pairs];
  // Predictive variance = observation noise + qᵀΣq. Each pair preserves
  // the training center (0.5, 0.5). Keep the vertical scale fixed.
  function height(x,z) {
    x -= .5; z -= .5;
    return Math.sqrt(noise + a*x*x + 2*b*x*z + c*z*z);
  }
  return {
    height, dots:locations.slice(0,8+2*pairs), pitch:.57,
    pins:checks.slice(0,2).map(([x,z])=>[x,z,`σ ${height(x,z).toFixed(3)}`]),
    readout:`Predictive σ: along ${height(...checks[0]).toFixed(3)} · across ${height(...checks[1]).toFixed(3)}`
  };
}

function poisson(shifts) {
  const [[bias,a,b]] = rates[(shifts-10)/5];
  const predict = (x,z) => Math.exp(bias+a*x+b*z);
  return {
    height:predict, pitch:.49,
    pins:rateChecks.slice(0,2).map(([x,z])=>[x,z,`${fmt(predict(x,z))} / SHIFT`]),
    readout:`Busy, low staffing: ${fmt(12/shifts)} observed · ${fmt(predict(1,0))} fitted per shift`
  };
}

function projection(k) {
  const [g,stored] = sketches[k/8-1];
  // Each angle picks a unit vector in a different plane. If B contains
  // the four projected basis vectors, g = BBᵀ and ||vB||² = v g vᵀ.
  function ratio(x,z) {
    const a = 2*Math.PI*x, b = 2*Math.PI*z;
    const u = Math.cos(a), v = Math.sin(a), s = -Math.cos(b), t = -Math.sin(b);
    return (u*(g[0]*u+g[1]*v+g[2]*s+g[3]*t) +
            v*(g[4]*u+g[5]*v+g[6]*s+g[7]*t) +
            s*(g[8]*u+g[9]*v+g[10]*s+g[11]*t) +
            t*(g[12]*u+g[13]*v+g[14]*s+g[15]*t))/2;
  }
  const pins = [[.25,.5],[.75,.25]].map(([x,z])=>[x,z,`${fmt(ratio(x,z))}×`]);
  return {
    height:(x,z)=>ratio(x,z)/2, pitch:.63, pins,
    readout:`First pair: ${fmt(ratio(0,0))}× squared distance · ${stored} of ${4*k} entries stored`
  };
}

export const models = [
  {
    id:"kde", name:"Kernel density estimation", build:density,
    title:"When do two peaks become one?",
    text:"Twelve observations share one location and seven share another. Each contributes a Gaussian bump. Widen the bandwidth to see two modes merge. Height is relative to the highest density in each view.",
    label:"Bandwidth h", range:[.07,.36,.01,.13]
  },
  {
    id:"logistic", name:"Logistic regression", build:logistic,
    title:"How sharp is the boundary?",
    text:"Height is the probability of class 1. The score is β(x − 0.6z − 0.2). Increase β to make probabilities more extreme. The 50% boundary stays on the same line.",
    label:"Slope β", range:[1,22,.5,9]
  },
  {
    id:"ridge", name:"Ridge regression", build:ridge,
    title:"Can a plane shrink?",
    text:"The four corners have targets 0.35, 1, 0 and 0.65 in order (0,0), (1,0), (0,1), (1,1). Ridge divides each slope by 1 + α here. The fitted plane rotates toward the mean height of 0.5.",
    label:"Penalty α", range:[0,5,.05,.2]
  },
  {
    id:"kmeans", name:"K-means", build:kmeans,
    title:"Where do the valleys meet?",
    text:"Height is the distance to the nearest fitted center. Each valley bottoms out at a center, and ridges mark ties. Change k to refit the same 15 observations. Inertia sums the squared distances at those observations.",
    label:"Centers k", range:[1,5,1,3]
  },
  {
    id:"knn", name:"K-nearest neighbors", build:knn,
    title:"Why the sudden steps?",
    text:"Five of the 15 observations belong to class 1. Height is the fraction of the k nearest rows voting for it. Moving across a step changes the vote by replacing a neighbor. Try k = 15.",
    label:"Neighbors k", range:[1,15,1,5]
  },
  {
    id:"lasso", name:"Lasso", build:lasso,
    title:"Why do weights hit zero?",
    text:"The axes are two weights from −1 to 1. The surface shows loss above its minimum, rescaled to fit. Add twice α times the sum of absolute weights to squared distance from (0.66, −0.32). Watch the minimum stick to the axes.",
    label:"Penalty α", range:[0,.85,.01,.18]
  },
  {
    id:"dbscan", name:"DBSCAN", build:dbscan,
    title:"Which rows become core points?",
    text:"Height counts observations within the radius, displayed on a relative scale. A training point becomes a core point at four neighbors, counting itself. A border point is within reach of a core point; all other rows are noise.",
    label:"Radius ε", range:[.08,.42,.01,.2]
  },
  {
    id:"tree", name:"Decision tree regression", build:tree,
    title:"Why do trees predict in steps?",
    text:"Each plateau is the mean of the training targets in a leaf. On the eight rows in the code lesson, the first cut is at x = 0.5. The next splits use z, then x again. Rotate overhead to see the rectangles.",
    label:"Maximum depth", range:[1,3,1,3]
  },
  {
    id:"forest", name:"Random forest regression", build:forest,
    title:"What changes when trees disagree?",
    text:"Rust trained 32 trees on bootstrap samples of the same 64 points. Each split considers one random feature. Start with a single tree and add more: the height is the mean prediction of the first N trees.",
    label:"Trees N", range:[1,trees.length,1,16]
  },
  {
    id:"boosting", name:"Gradient boosting regression", build:boosting,
    title:"What does the next tree fix?",
    text:"Start with the mean on the forest’s 64 points. Each new tree predicts the remaining error. Add 18% of that correction to the surface and watch the training mean squared error (MSE) fall.",
    label:"Boosting stage", range:[1,corrections.length,1,16]
  },
  {
    id:"lof", name:"Local outlier factor", build:lof,
    title:"When does a point look isolated?",
    text:"The dots are training points. Higher ground means a new point lies in a sparser area than its neighbors. A factor of 1 means similar density. The default outlier cutoff of 1.5 sits halfway up the vertical scale.",
    label:"Neighbors k", range:[2,9,1,4]
  },
  {
    id:"covariance", name:"Covariance shrinkage", build:shrinkage,
    title:"Can two equally distant points look different?",
    text:"Both probes are equally far from the mean. The fitted Gaussian gives more weight to points along the data’s diagonal. Height is density relative to the peak. Raise shrinkage to 1 to give every direction the same variance.",
    label:"Shrinkage α", range:[0,1,.01,.25]
  },
  {
    id:"qda", name:"Quadratic discriminant analysis", build:qda,
    title:"Can classes share a center and still be separable?",
    text:"One class follows the rising diagonal and the other follows the falling diagonal. Their centers coincide, so a shared covariance gives a tie. QDA fits each shape separately. Raise regularization to make both covariances approach the identity.",
    label:"Regularization", range:[0,1,.01,.02]
  },
  {
    id:"kernel-ridge", name:"Kernel ridge regression", build:kernelRidge,
    title:"How far does one observation reach?",
    text:"Each of the five dots marks a training location. Height is the fitted value. A larger γ narrows the radial basis functions. Watch the low target near the center pull the fit down, then see what happens between the dots.",
    label:"RBF γ", range:[1,ridgeWeights.length,1,16]
  },
  {
    id:"kernel-pca", name:"Kernel PCA", build:kernelPCA,
    title:"Can one coordinate distinguish two rings?",
    text:"Height shows the first kernel principal component, with zero halfway up. The dots form two rings. At γ = 5 the leading direction runs from left to right. Increase γ until a different direction takes over: inner versus outer. Training uses no ring labels.",
    label:"RBF γ", range:[1,axes.length,1,18]
  },
  {
    id:"label-spreading", name:"Label spreading", build:labelSpreading,
    title:"Can two labels trace two crescents?",
    text:"Only the two circled points have labels. Rust diffuses their scores through the other 24 points. Height shows the predicted probability of class 1. Increase γ to weaken shortcuts between the crescents, then rotate overhead to trace the boundary.",
    label:"RBF γ", range:[5,5*diffusion.length,5,200]
  },
  {
    id:"knn-imputer", name:"KNN imputation", build:imputation,
    title:"Why does one row carve a valley?",
    text:"Height estimates a missing third measurement from the k nearest rows, weighted by inverse distance. Six donors have both coordinates. The seventh knows only x = 0.35. Anywhere on that line it matches exactly and contributes its value of 0.10. Try k = 1, then add neighbors.",
    label:"Neighbors k", range:[1,sensors.length,1,4]
  },
  {
    id:"bayesian-ridge", name:"Bayesian ridge uncertainty", build:bayesianRidge,
    title:"Where is a prediction less certain?",
    text:"Height is the predicted standard deviation of a new observation. Eight dots lie on one diagonal. The two rings are equally far from the center, but only one lies along that diagonal. Add training pairs across it. Which uncertainty falls faster?",
    label:"Extra pairs", range:[0,posteriors.length-1,1,0]
  },
  {
    id:"poisson", name:"Poisson regression", build:poisson,
    title:"How long did it take to see 12 incidents?",
    text:"Height is the predicted incident rate per shift. The axes run from quiet to busy and from low to high staffing. The busy, low-staffing group reported 12 incidents. Increase its shifts, keeping the other groups at 40 shifts each. Rust refits all four rates together.",
    label:"Shifts observed", range:[10,100,5,10]
  },
  {
    id:"random-projection", name:"Sparse random projection", build:projection,
    title:"Which distances survive compression?",
    text:"Each axis rotates one vector through a full circle. The two circles occupy separate planes in 256 dimensions, so every pair starts the same distance apart. Halfway up means the squared distance is unchanged. Peaks stretch pairs and valleys compress them. Increase k and look for a flatter surface.",
    label:"Dimensions k", range:[8,8*sketches.length,8,8]
  },
  {
    id:"mini-batch", name:"Mini-batch K-means", build:miniBatch,
    title:"How far behind do the centers fall?",
    text:"Two groups move by 0.025 along each axis per batch. Mint dots show the eight newest rows. Each peak marks a running center, with height 1 / (1 + 35d²) for distance d to the nearer center. Advance the stream and compare the peaks to the dots.",
    label:"Batch number", range:[1,stream.length,1,8]
  },
  {
    id:"bisecting", name:"Bisecting K-means", build:bisect,
    title:"Why does distance jump at a split?",
    text:"Start with two groups. Each extra leaf splits the group with the most squared error. Height is distance to the center reached by following the tree. A closer center can lie across an earlier split. Compare the cliffs here with the ridges in K-means.",
    label:"Leaves", range:[2,divisions.length+1,1,3]
  },
  {
    id:"mean-shift", name:"Mean shift", build:meanShift,
    title:"Where does a neighborhood stop moving?",
    text:"Each observation adds a rounded hill of height 1 − d²/h² inside radius h and zero outside. Moving to the local mean climbs the combined surface. Rust starts at each observation and removes nearby duplicates. Mint dots mark the retained modes; heights are relative to the tallest marked mode.",
    label:"Bandwidth h", range:[.12,.6,.02,.22]
  },
  {
    id:"affinity", name:"Affinity propagation", build:affinity,
    title:"Which rows get to represent the rest?",
    text:"Each mint dot is a training row elected as an exemplar. Height shows the local gain from using the nearest exemplar over representing yourself: 1 − d² / |preference|, clipped at zero. Raise the preference toward zero to make self-representation cheaper.",
    label:"Preference", range:[-.8,-.02,.02,-.06]
  },
  {
    id:"ward", name:"Ward linkage", build:ward,
    title:"Which merge costs the least?",
    text:"Rust builds one tree for 15 observations. Cut it at different group counts. Each peak marks a group mean. The surface is high where adding a point would cost little squared error: the smallest increase is n d² / (n + 1), for group size n and distance d to its mean.",
    label:"Groups", range:[1,wardCuts.length,1,3]
  },
  {
    id:"birch", name:"BIRCH", build:birch,
    title:"How much of a stream fits in a tree?",
    text:"Each dot summarizes sensor readings. The tree absorbs a row only if the resulting RMS radius fits the limit. To show where the readings were concentrated, each summary contributes a Gaussian hill weighted by its row count and widened by its radius. Raise the limit and look for lost detail.",
    label:"Radius limit", range:[.02,.3,.02,.08]
  },
  {
    id:"optics", name:"OPTICS", build:optics,
    title:"How does a dense neighborhood spread?",
    text:"Step through the reachability order. Each visited row offers a route to a location at the larger of its core radius and the distance there. A high surface means a cheap route from any visited row. Flat tops appear because the fourth neighbor sets a minimum cost.",
    label:"Rows visited", range:[1,prefixes.length,1,11]
  },
  {
    id:"hdbscan", name:"HDBSCAN", build:hdbscan,
    title:"Which points belong most strongly?",
    text:"Two crescents sit among stray observations. Raise the neighbor count used to measure density. Each assigned point contributes a small hill as tall as its membership strength. The tallest local hill sets the height. Noise contributes nothing. Callouts mark representative observations.",
    label:"Core neighbors", range:[2,strengths.length+1,1,4]
  },
  {
    id:"spectral", name:"Spectral clustering", build:spectral,
    title:"Can a cluster wrap around another?",
    text:"The two rings have the same center. Rust links each row to its nearest neighbors, embeds the graph and uses pivoted QR to divide it. Height shows the smoothed concentration of rows grouped with the anchor. Add neighbors until connections cross the gap between rings.",
    label:"Neighbors", range:[5,35,2,9]
  },
  {
    id:"mds", name:"Multidimensional scaling", build:mds,
    title:"Where should the next point go?",
    text:"Seven sites have known pairwise distances. Pause the optimizer after any step. Hold six sites fixed and imagine moving A across the map. Height is the cost of getting A’s six distances wrong. Low ground means a better fit. The total stress includes every pair.",
    label:"Optimizer steps", range:[1,stressMaps.length,1,4]
  },
  {
    id:"isomap", name:"Isomap", build:isomap,
    title:"When does a graph invent a shortcut?",
    text:"Follow 39 stops around a curved trail. Height along the ridge grows with shortest-path distance from the start. Increase the number of neighbors until a link jumps across the gap. Can a line still preserve the travel distances?",
    label:"Neighbors", range:[2,17,1,3]
  },
  {
    id:"lle", name:"Locally linear embedding", build:localMap,
    title:"Which stops shape a new location?",
    text:"The dots follow the same trail as in Isomap. Rust learns one coordinate per stop with regularization 0.03, then interpolates locations across the plane using nearby stops. Height shows the coordinate on a compressed scale. Cliffs can appear where a small move changes the chosen neighbors.",
    label:"Neighbors", range:[3,12,1,4]
  },
  {
    id:"tsne", name:"t-SNE", build:tsne,
    title:"Which neighbors survive the map?",
    text:"Each dot is a five-feature row mapped to two dimensions. Hills show where dots gather, with each fit scaled to the frame. Perplexity sets the effective neighborhood size. Look for a high trustworthiness score: it falls when distant rows become close neighbors on the map.",
    label:"Perplexity", range:[4,28,2,12]
  },
  {
    id:"pls", name:"Partial least squares · SVD", build:g=>paired(g,false),
    title:"Can a louder signal win?",
    text:"Two instruments measure the same 64 samples. Signal A has correlation 0.96, B only 0.52. Turn up B on both instruments. Each axis rotates one instrument’s projection by half a turn. Height is squared covariance relative to the peak. Rust fits PLSSVD without standardizing the columns.",
    label:"Signal B gain", range:[.6,2.4,.1,1.6]
  },
  {
    id:"cca", name:"Canonical correlation", build:g=>paired(g,true),
    title:"Can you turn up a correlation?",
    text:"Try the same instruments as in partial least squares. Each axis rotates a projection. CCA divides covariance by both score deviations. Height is squared correlation relative to the peak. Amplify B and watch the ridges change shape while A keeps the highest correlation.",
    label:"Signal B gain", range:[.6,2.4,.1,1.6]
  },
  {
    id:"multitask", name:"Multi-task Lasso", build:multitask,
    title:"When do two slopes disappear together?",
    text:"One feature predicts two targets. Each axis gives one unpenalized slope from −5 to 5. Height is the fitted pair’s length, scaled to the tallest corner. Rust shrinks the length by α. Watch the flat floor expand: inside it, the feature drops out of both predictions.",
    label:"Penalty α", range:[.25,5,.25,3]
  },
  {
    id:"elastic-cv", name:"Elastic net cross-validation", build:validation,
    title:"How much shrinkage helps on new rows?",
    text:"Rust tries 289 penalty settings on four validation folds. From the back corner, α increases to the right and the penalty changes from L1 to L2 toward the left. Height is mean squared error above the best setting, rescaled for each view. Add noise to the same 64 targets and follow the minimum.",
    label:"Noise multiplier", range:[.25,3,.25,1.75]
  },
  {
    id:"pursuit", name:"Orthogonal matching pursuit", build:pursuit,
    title:"How many bumps rebuild a landscape?",
    text:"Each of eight features is a Gaussian bump at a fixed location. Rust fits 529 height readings. At each step it chooses the bump most correlated with the remaining error, then refits every selected weight. Watch the weights change as the map fills in.",
    label:"Feature budget", range:[1,8,1,4]
  },
  {
    id:"lasso-lars", name:"Least-angle Lasso", build:angle,
    title:"Can a slope come back with the opposite sign?",
    text:"The axes are the two slopes from the code lesson. Higher ground means lower penalized loss. Mint dots trace the Rust fit as α changes. Start at α = 1 and move left: the first slope turns positive, sits at zero from 0.60 to 0.20, then returns negative.",
    label:"Penalty α", range:[0,1,.05,.35]
  },
  {
    id:"huber", name:"Huber regression", build:huber,
    title:"How much does a bad reading count?",
    text:"Time and sensor reading form the two axes. Rust fits a cubic curve to 41 readings, including six glitches. Height shows the weight relative to squared loss: 1 near the curve, smaller beyond ε times the fitted noise scale. Change ε to refit the curve and the scale together.",
    label:"Cutoff ε", range:[1.1,3.1,.1,1.5]
  },
  {
    id:"ransac", name:"RANSAC regression", build:consensus,
    title:"Which line has the most witnesses?",
    text:"From the back corner, slope increases to the right and intercept to the left. Height counts observations within the error limit of each candidate line. Rust samples pairs and refits on the winning set. The refitted line can bring a different number of points within range.",
    label:"Error limit", range:[.03,.45,.03,.12]
  },
  {
    id:"ridge-cv", name:"Ridge leave-one-out", build:deleted,
    title:"Which reading is hard to predict?",
    text:"From the back corner, move right through 17 readings and left through 17 ridge penalties on a log scale. Height is the absolute error when the model omits that row, relative to the largest error. Add a spike to row 14. The dots follow the penalty with the lowest mean squared error.",
    label:"Added to row 14",range:[0,3,.25,1.25]
  },
  {
    id:"ridge-classifier",name:"Ridge classifier",build:margin,
    title:"How far does a class weight reach?",
    text:"A ridge classifier sees just one feature: squared distance to the center. Height shows its signed score, compressed at the extremes. The mint ring marks zero. Increase the weight of positive examples to see where the prediction changes sign.",
    label:"Positive weight",range:[.5,4,.25,1.5]
  },
  {
    id:"logistic-cv",name:"Logistic cross-validation",build:logitPath,
    title:"How confident should a prediction be?",
    text:"The two inputs and their product predict a binary label. Rust tries seven penalties in five stratified folds, then refits the winner on all 81 points. Height is the probability of class 1. Flip some labels and watch how the steepness changes.",
    label:"Flipped labels",range:[0,20,1,4]
  },
  {
    id:"quantile",name:"Quantile regression",build:duration,
    title:"How early should you leave?",
    text:"The axes show departure time and trip distance. Height shows predicted travel time on the same scale for every quantile. At 0.50 you see the median. At 0.90 a late arrival costs nine times as much per minute as an early one. Compare the two rush hours.",
    label:"Quantile",range:[.1,.9,.05,.8]
  },
  {
    id:"sgd-regression",name:"Online SGD regression",build:wind,
    title:"Can a map follow a wind shift?",
    text:"Height shows predicted eastward wind across a square region. Each batch adds 25 readings to a linear model of three waves. The wind pattern reverses at batch 9. Watch the error jump and then fall as new readings arrive, without replaying any old ones.",
    label:"Batch",range:[1,16,1,7]
  },
  {
    id:"sgd-classifier",name:"Online SGD classification",build:front,
    title:"How quickly does a front take shape?",
    text:"Height estimates the chance of rain from a position and two wave features. Each pass updates a logistic classifier one station at a time. The surface uses the average of the weights seen so far. Follow the mint dots where rain and dry weather are equally likely.",
    label:"Passes",range:[1,24,1,6]
  },
  {
    id:"one-class",name:"One-class SGD",build:support,
    title:"Which readings fall outside normal operation?",
    text:"Two sensors record 80 normal operating points. A one-class model uses two Gaussian features to learn their usual range. Height shows the signed score, compressed at the extremes. Increasing ν usually leaves more training points outside, but the exact count depends on the fit.",
    label:"ν",range:[.05,.6,.05,.25]
  },
  {
    id:"fastica",name:"Independent components",build:separate,
    title:"Can you remove the second track?",
    text:"Two microphones pick up two independent tones. The axes are the phases of tracks A and B. Height starts as the first microphone’s signal. Blend in the track recovered by FastICA. At 100%, moving along B’s axis should barely change the height.",
    label:"Separation %",range:[0,100,5,35]
  },
  {
    id:"factor-analysis",name:"Factor analysis",build:instruments,
    title:"When should two sensors agree?",
    text:"Both sensors measure one hidden signal, each with its own noise. The axes show their readings. Height is the fitted Gaussian density relative to its peak. Add independent noise to the training readings and see how the narrow ridge of agreement broadens.",
    label:"Noise σ",range:[.2,1.5,.1,.5]
  },
  {
    id:"nmf",name:"Nonnegative matrix factorization",build:notes,
    title:"How many sounds make this chord?",
    text:"The axes are time and frequency. Height shows reconstructed sound intensity. Each part has a fixed frequency profile and a volume that changes over time. NMF adds the parts together. Increase the rank and watch for a faint fourth sound near the end.",
    label:"Parts",range:[1,4,1,3]
  },
  {
    id:"mini-batch-nmf",name:"Mini-batch NMF",build:pickups,
    title:"Where should the bikes wait tomorrow?",
    text:"Bike pickups clustered near the station for eight days, then shifted toward campus for two days. MiniBatchNMF updates one spatial profile per day. Height estimates pickups at each location. Lower the memory factor to give yesterday’s evidence more weight than last week’s.",
    label:"Memory",range:[0,1,.05,.8]
  },
  {
    id:"topic-mixtures",name:"Latent Dirichlet allocation",build:topics,
    title:"How evenly does a note mix two topics?",
    text:"A topic model learns from six notes about music and space. The axes count “guitar” and “moon” from 0 to 16. Height shows topic entropy: one bit at an even split, close to zero when one topic dominates. Raise the prior α and check how much a single word can tell you.",
    label:"Prior α",range:[.05,1,.05,.35]
  },
  {
    id:"dictionary",name:"Dictionary learning",build:brushwork,
    title:"How many brush marks make this image?",
    text:"A dictionary learns five reusable patterns from 15 grayscale images. Each pattern is called an atom. Orthogonal matching pursuit uses a few atoms to rebuild a new image. Height is reconstructed brightness. Increase the budget and watch for the small dot inside the ring.",
    label:"Atom budget",range:[1,5,1,3]
  },
  {
    id:"sparse-pca",name:"Sparse PCA",build:thermal,
    title:"Which thermometers track the heat cycle?",
    text:"A grid of rooftop sensors records 16 temperatures per location. Sparse PCA learns one shared pattern. Height shows each sensor’s absolute loading relative to the largest. Raise the penalty to exclude weak sensors, then compare the number retained with the reconstruction error.",
    label:"Penalty α",range:[0,3.2,.2,1.2]
  },
  {
    id:"quantile-map",name:"Quantile transformer",build:parcelRanks,
    title:"Which delivery sits in the middle?",
    text:"The axes show package weight from 0 to 10 kg and distance from 0 to 60 km. Height peaks where both percentile ranks are 50%. Two landmarks use only the extremes. Add more to learn from 121 deliveries and see how the test package ranks.",
    label:"Landmarks",range:[2,20,1,7]
  },
  {
    id:"power-map",name:"Power transformer",build:rainfall,
    title:"What does a downpour hide?",
    text:"Height starts as rainfall above a 1 mm baseline. One intense storm makes a weaker front hard to see. Rust fits a Box–Cox exponent to 4,225 positive readings. Blend toward the transformed map, keeping the peak at the same height in both views.",
    label:"Box–Cox %",range:[0,100,5,45]
  },
  {
    id:"bins",name:"K-bins discretizer",build:contours,
    title:"How many elevation bands preserve a mountain pass?",
    text:"Rust groups 4,225 elevations with one-dimensional k-means. Each terrace shows the midpoint of a band. Change the number of bands and watch the pass between the summits. The error measures how far the map moves each reading, on average.",
    label:"Bands",range:[2,10,1,6]
  },
  {
    id:"splines",name:"Periodic splines",build:rushHours,
    title:"When does the station fill up?",
    text:"The axes cover 24 hours and seven days starting Monday. Height estimates rider counts. Periodic splines blend nearby time slots across midnight and the end of the week. Start at degree zero to see the original two-hour blocks, then smooth the rush-hour peaks.",
    label:"Degree",range:[0,5,1,3]
  },
  {
    id:"target-encoding",name:"Target encoding",build:cafeScores,
    title:"How much is a five-star rating worth?",
    text:"Each point on this city grid represents a café. Two cafés earn five stars, one from a single review and one from sixty. Height shows the score for a future visit. Add the equivalent of several city-average reviews and see which rating changes more.",
    label:"Prior reviews",range:[0,20,1,3]
  },
  {
    id:"select-fdr",name:"False discovery rate",build:discoveries,
    title:"Can one sensor change another’s fate?",
    text:"The axes are p-values for sensors S1 and S3, from 0 to 0.05. Height counts how many of five sensors pass the Benjamini–Hochberg rule. At 5%, compare the two marked points. Only S3’s p-value rises, but S1 drops out too. Move the target to 6%. What changes?",
    label:"Target α (%)",range:[0,10,1,5]
  },
  {
    id:"weighted-dbscan",name:"Weighted DBSCAN",build:weightedDbscan,
    title:"Can a point lose its neighbors’ support?",
    text:"Height shows the sum of weights within one unit. The flat middle level is zero. Points at 0 and 1 weigh +2 and +1. Slide the −3 point left. At position 2, the point at 1 loses core status but still touches a core point. At 1, the whole cluster disappears.",
    label:"Position of −3",range:[0,5,.25,5]
  },
  {
    id:"sigmoid-step",name:"One-class sigmoid SVM",build:sigmoidStep,
    title:"Which test reading moves inside?",
    text:"The dots are training readings A = (2, 0) and B = (1, d). Each axis runs from −0.5 to 2.5. Raise d from 0 to 2. P and Q stay fixed, but the fitted boundary moves. The halfway height means a score of zero. Watch when A starts to carry some of the weight.",
    label:"Reading B: d",range:[0,2,.1,1.5]
  },
  {
    id:"variance-layout",name:"Variance threshold",build:varianceLayout,
    title:"When do two readings stop looking identical?",
    text:"A alternates between a trillion and a trillion plus one. B alternates between 0 and 2. Height is squared distance to the row-order mean using sensors above a 0.4 variance cutoff. P and Q differ only on A. Add more pairs and watch the trough turn into a bowl as rounding pushes A past the cutoff.",
    label:"Rows (thousands)",range:[5,100,5,75]
  },
  {
    id:"batch-loss",name:"MLP minibatch loss",build:batchLoss,
    title:"Does the last reading matter more?",
    text:"A network learns one number from three readings. The axes vary the first and last readings from 1 to 5. The middle one stays at 3. Height is the second epoch’s loss. The first two readings share an update. The last gets its own. At a learning rate of 1, why do the two marked orders give equal losses?",
    label:"Learning rate",range:[.05,1,.05,.6]
  },
  {
    id:"rfecv-step",name:"RFECV step size",build:rfecvStep,
    title:"What does dropping two sensors at once cost?",
    text:"Sensor A has strength 3. The axes vary B’s strength from 1.2 to 2.8 and C’s daily reversal from 0 to 3. Height is the validation R² lost when we drop two sensors at once and skip testing A with B. At the crest, keeping all three ties with keeping A alone. Change the ridge penalty to move that boundary.",
    label:"Ridge penalty α",range:[1,24,1,1]
  },
  {
    id:"blank-note",name:"PCA on sparse rows",build:blankNote,
    title:"What does PCA put in a blank note?",
    text:"One note says “sun” four times. Another says “rain” three times. The axes count those words in a new note. Height is the squared error after compressing it to one number and back. The trough follows the fitted line. Add training notes with neither word. Which corner gets closer to the trough?",
    label:"Blank notes",range:[0,18,1,2]
  },
  {
    id:"repeat-sensor",name:"Gaussian process uncertainty",build:repeatSensor,
    title:"Where does a second reading help?",
    text:"A sensor sits at the center. Each new measurement reads +1 with independent noise of variance one. Height is the standard deviation of the underlying signal. Both axes run from −2 to 2 in units of the RBF length scale. Find the number of readings that halves the height at the center. What happens near the edge?",
    label:"Readings",range:[1,15,1,7]
  },
  {
    id:"signed-votes",name:"Signed hard votes",build:signedVotes,
    title:"Can a class win without a vote?",
    text:"Two models pick bins 7 and 41. The axes vary their weights from −2 to +2. The flat region shows where bin 12 wins with a score of zero, even though neither chose it. Height is the highest score. Give 12 a vote of its own with the slider. At a tie, the smaller bin number wins.",
    label:"Weight on bin 12",range:[-2,2,.25,0]
  },
  {
    id:"fourth-row",name:"Histogram leaf counts",build:fourthRow,
    title:"Can a row with zero weight unlock a split?",
    text:"Two readings at 0 give 0, one at 1 gives 9. A fourth has weight zero. One axis moves that row from 0 to 1; the other moves the query. Height is the prediction after one tree. The flat half stays at 3. On the other half the fourth row is past 0.5, so each leaf has two rows. How does the learning rate change the step?",
    label:"Learning rate",range:[.1,1,.1,.8]
  },
  {
    id:"rain-rule",name:"Bernoulli naive Bayes",build:rainRule,
    title:"Does a new cutoff rewrite yesterday?",
    text:"A rain sensor reports 1 on a wet day and 0 on a dry day. Count signals above zero as hits. The next pair reads 1 and 2. One axis sets a new cutoff from 0 to 2.5 for that pair and the other gives a test signal from 0 to 3. Height is the probability of rain. Raise smoothing to pull both forecasts toward 50%.",
    label:"Smoothing α",range:[.1,2,.1,.5]
  }
];
