export function pairCameraSamples(primary,companion){
  const cameras=[primary,companion].map(rows=>rows.filter(row=>
    Number.isFinite(row.draw_ms) && Number.isFinite(row.clock_error_ms) && row.clock_error_ms>=0
  ).sort((a,b)=>a.draw_ms-b.draw_ms));
  // Match on timing before inspecting wrist results. Reject ties and require mutual matches.
  function closest(rows,others){
    const matches=new Map();
    let first=0;
    for(const row of rows){
      while(first<others.length && others[first].draw_ms<row.draw_ms-250)first++;
      let limit=Infinity;
      for(let i=first;i<others.length && others[i].draw_ms<=row.draw_ms+250;i++){
        const other=others[i];
        const bound=Math.abs(row.draw_ms-other.draw_ms)+row.clock_error_ms+other.clock_error_ms;
        if(bound>250)continue;
        if(bound<limit){
          matches.set(row,other);
          limit=bound;
        }else if(bound===limit)matches.delete(row);
      }
    }
    return matches;
  }
  const [left,right]=cameras;
  const reverse=closest(right,left);
  return [...closest(left,right)].filter(([a,b])=>reverse.get(b)===a);
}
