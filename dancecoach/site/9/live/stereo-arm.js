// OpenCV's five-coefficient radial/tangential model and camera-1 coordinate frame.
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const mv=(m,v)=>m.map(row=>dot(row,v));
const transpose=m=>m[0].map((_,i)=>m.map(row=>row[i]));
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const norm=v=>Math.hypot(...v);
const vector=(v,n)=>Array.isArray(v) && v.length===n && v.every(Number.isFinite);
const matrix=m=>Array.isArray(m) && m.length===3 && m.every(r=>vector(r,3));

function distort(x,y,d){
  const [k1,k2,p1,p2,k3]=d,r=x*x+y*y,scale=1+r*(k1+r*(k2+r*k3));
  return [x*scale+2*p1*x*y+p2*(r+2*x*x),y*scale+p1*(r+2*y*y)+2*p2*x*y];
}

export function readCalibration(fit,room,sizes,sources=[null,null]){
  if(fit.room!==room || JSON.stringify(fit.camera_sizes_wh)!==JSON.stringify(sizes))
    throw Error('Use a calibration from this room with the same camera resolutions.');
  const fitted=fit.camera_sources??[null,null];
  if(!Array.isArray(fitted) || fitted.length!==2 || fitted.some((v,i)=>v!==(sources[i]??null)))
    throw Error('The camera sources differ from this calibration. Fit board pairs from the current cameras.');
  const k=fit.intrinsics,d=fit.distortion?.map(row=>row.flat()),r=fit.camera1_to_camera2_rotation,t=fit.camera1_to_camera2_translation_mm;
  if(k?.length!==2 || !k.every(m=>matrix(m) && m[0][0]>0 && m[1][1]>0) || d?.length!==2 ||
     !d.every(v=>vector(v,5)) || !matrix(r) || !vector(t,3) || norm(t)<1e-6)
    throw Error('The file must contain the fitted camera matrices and distortion coefficients.');
  return {k,d,r,t,sizes};
}

export function reconstructPoint(cal,points){
  if(points.some(p=>!vector(p,2) || p.some(v=>v<0 || v>1)))return null;
  const pixels=points.map((p,i)=>p.map((v,j)=>v*cal.sizes[i][j]));
  const rays=pixels.map(([u,v],i)=>{
    const k=cal.k[i],xd=(u-k[0][2])/k[0][0],yd=(v-k[1][2])/k[1][1];
    let x=xd,y=yd;
    for(let j=0;j<15;j++){
      const [dx,dy]=distort(x,y,cal.d[i]);x+=xd-dx;y+=yd-dy;
    }
    return [x,y,1];
  });
  const rt=transpose(cal.r),a=rays[0],b=mv(rt,rays[1]),c=mv(rt,cal.t).map(v=>-v);
  const aa=dot(a,a),ab=dot(a,b),bb=dot(b,b),det=aa*bb-ab*ab;
  const angle=Math.atan2(Math.sqrt(Math.max(0,det)),ab)*180/Math.PI;
  if(!Number.isFinite(angle) || angle<1)return null;
  const s=(bb*dot(a,c)-ab*dot(b,c))/det,t=(ab*dot(a,c)-aa*dot(b,c))/det;
  if(s<=0 || t<=0)return null;
  const xyz=a.map((v,i)=>(s*v+c[i]+t*b[i])/2);
  const second=mv(cal.r,xyz).map((v,i)=>v+cal.t[i]);
  const errors=[xyz,second].map(([x,y,z],i)=>{
    const [u,v]=distort(x/z,y/z,cal.d[i]),k=cal.k[i];
    return norm(sub([k[0][0]*u+k[0][2],k[1][1]*v+k[1][2]],pixels[i]));
  });
  const error=Math.max(...errors);
  if(!Number.isFinite(error) || error>5)return null;
  return {xyz,error,angle};
}

// Sample each image coordinate at its selected pixel and two pixels either side.
export function tapHeightRange(cal,points,floor){
  const offsets=[-2,0,2],heights=[];
  for(const ax of offsets)for(const ay of offsets)for(const bx of offsets)for(const by of offsets){
    const delta=[[ax,ay],[bx,by]];
    const shifted=points.map((p,i)=>p.map((v,j)=>v+delta[i][j]/cal.sizes[i][j]));
    const point=reconstructPoint(cal,shifted);
    if(point)heights.push((floor.offset_mm+dot(floor.normal,point.xyz))/10);
  }
  // Round outward so display precision cannot narrow the sampled range.
  return {accepted:heights.length,low_cm:heights.length?Math.floor(Math.min(...heights)*10)/10:null,
    high_cm:heights.length?Math.ceil(Math.max(...heights)*10)/10:null};
}

// The 7 by 5 ChArUco board has six inner corners per row, in ID order.
export function checkBoardGeometry(cal,board,square){
  if(!Number.isFinite(square) || square<=0)throw Error('The fit needs the measured board square edge.');
  const corners=board.ids.map((id,i)=>reconstructPoint(cal,board.xy.map((pixels,v)=>
    pixels[i].map((px,axis)=>px/cal.sizes[v][axis]))));
  const good=corners.filter(Boolean);
  const rms=good.length?Math.sqrt(good.reduce((sum,p)=>sum+p.error**2,0)/good.length):null;
  const edges=[];
  let adjacent=0;
  for(let i=0;i<corners.length;i++)for(let j=i+1;j<corners.length;j++){
    const a=board.ids[i],b=board.ids[j];
    if(Math.abs(a%6-b%6)+Math.abs(Math.floor(a/6)-Math.floor(b/6))!==1)continue;
    adjacent++;
    if(corners[i] && corners[j])edges.push(Math.abs(norm(sub(corners[i].xyz,corners[j].xyz))-square));
  }
  if(adjacent<2)throw Error('Show more neighboring board corners in both views and check again.');
  const edgeError=edges.length?edges.reduce((sum,x)=>sum+x,0)/edges.length:null;
  return {corners:corners.length,reconstructed:good.length,edges:edges.length,rms_px:rms,mean_edge_error_mm:edgeError,
    passed:good.length===corners.length && rms<=2 && edgeError!==null && edgeError<=square*.05};
}

// Fit XYZ as an affine function of the ChArUco grid coordinates. Its two
// directions span the plane; choose the normal pointing toward camera 1.
export function boardPlane(cal,board,square){
  const pts=board.ids.map((id,i)=>({u:id%6,v:Math.floor(id/6),
    xyz:reconstructPoint(cal,board.xy.map((view,j)=>view[i].map((x,k)=>x/cal.sizes[j][k])))?.xyz}));
  if(pts.some(p=>!p.xyz) || new Set(pts.map(p=>p.u)).size<3 || new Set(pts.map(p=>p.v)).size<3)
    throw Error('Show at least three rows and columns of the flat board in both views.');
  const mean=f=>pts.reduce((sum,p)=>sum+f(p),0)/pts.length;
  const center=[0,1,2].map(k=>mean(p=>p.xyz[k])),u=mean(p=>p.u),v=mean(p=>p.v);
  const uu=mean(p=>(p.u-u)**2),vv=mean(p=>(p.v-v)**2),uv=mean(p=>(p.u-u)*(p.v-v));
  const det=uu*vv-uv*uv;
  if(det<1e-6)throw Error('The visible board corners do not span a floor plane.');
  const xu=center.map((c,k)=>mean(p=>(p.u-u)*(p.xyz[k]-c)));
  const xv=center.map((c,k)=>mean(p=>(p.v-v)*(p.xyz[k]-c)));
  const a=xu.map((x,k)=>(vv*x-uv*xv[k])/det),b=xv.map((x,k)=>(uu*x-uv*xu[k])/det);
  const cross=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const normal=cross.map(x=>x*Math.sign(-dot(cross,center))/norm(cross));
  const offset=-dot(normal,center),rms=Math.sqrt(mean(p=>(dot(normal,p.xyz)+offset)**2));
  if(!(offset>0 && Number.isFinite(rms) && rms<=.05*square))
    throw Error('The reconstructed board corners do not give a consistent floor plane.');
  return {normal,offset_mm:offset,plane_rms_mm:rms};
}

export function bracketSamples(primary,samples){
  const sorted=samples.filter(s=>s.pose?.detected_up_to_two===1).sort((a,b)=>a.ms-b.ms);
  const before=sorted.filter(s=>s.ms<primary.ms).at(-1);
  const after=sorted.find(s=>s.ms>primary.ms);
  if(!before || !after || after.seq!==before.seq+1 || (before.source??null)!==(after.source??null) || after.size.some((v,i)=>v!==before.size[i]))return null;
  const left=primary.ms-before.ms,right=after.ms-primary.ms;
  if(left<=primary.error+before.error || right<=primary.error+after.error ||
     after.ms-before.ms+before.error+after.error>250)return null;
  return {before,after,fraction:left/(left+right)};
}

export function interpolateWrist(bracket,name){
  const start=bracket.before.pose.points[name],end=bracket.after.pose.points[name];
  if(!vector(start,2) || !vector(end,2))return null;
  return start.map((v,i)=>v+bracket.fraction*(end[i]-v));
}

// Straight-line reach as a fraction of the same dancer's bent-arm path.
export function measureStereoArm(cal,side,pairFor){
  const missing=[],points={};
  for(const joint of ['shoulder','elbow','wrist']){
    const pair=pairFor(side+'_'+joint);
    const point=reconstructPoint(cal,pair);
    points[joint]=point;
    if(point)continue;
    const cameras=[];
    pair.forEach((pixel,i)=>{
      if(!vector(pixel,2) || pixel.some(v=>v<0 || v>1))cameras.push(i+1);
    });
    missing.push(cameras.length?joint+' unavailable in camera '+cameras.join(' and '):joint+' failed the stereo geometry check');
  }
  const {shoulder,elbow,wrist}=points;
  let ratio=null;
  if(!missing.length){
    const upper=norm(sub(elbow.xyz,shoulder.xyz)),fore=norm(sub(wrist.xyz,elbow.xyz));
    if(Math.min(upper,fore)>=1)ratio=norm(sub(wrist.xyz,shoulder.xyz))/(upper+fore);
    else missing.push('reconstructed arm segment shorter than 1 mm');
  }
  return {wrist,ratio,missing};
}

export function stereoArmReach(cal,side,pairFor){
  return measureStereoArm(cal,side,pairFor).ratio;
}

// The latest draw on each stream defines that stream's current lens and resolution.
export function recentAlignedPair(first,second){
  if(!first.length || !second.length)return null;
  const newest=Math.max(first.at(-1).ms,second.at(-1).ms);
  function eligible(list){
    const end=list.at(-1),rows=[];
    for(let i=list.length-1;i>=0;i--){
      const s=list[i];
      if(s.source!==end.source || s.size.some((n,j)=>n!==end.size[j]))break;
      if(newest-s.ms+s.error<=250)rows.push(s);
    }
    return rows;
  }
  let pair=null,bound=Infinity,time=-Infinity;
  const other=eligible(second);
  for(const a of eligible(first))for(const b of other){
    const gap=Math.abs(a.ms-b.ms)+a.error+b.error;
    const shared=Math.min(a.ms,b.ms);
    if(gap<=250 && (gap<bound || (gap===bound && shared>time))){
      pair=[a,b];bound=gap;time=shared;
    }
  }
  return pair;
}
