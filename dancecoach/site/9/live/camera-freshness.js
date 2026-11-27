export function availabilityBound(row){
  const {draw_ms,available_ms,clock_error_ms}=row;
  if(![draw_ms,available_ms,clock_error_ms].every(Number.isFinite) || clock_error_ms<0)return null;
  return available_ms-draw_ms+clock_error_ms;
}

export function cameraFreshness(rows,received){
    const upper=rows.map(availabilityBound).filter(ms=>ms!==null);
    const within=upper.filter(ms=>ms>=0 && ms<=1500).length;
    return {server_sequence_through:received,frames_retrieved:rows.length,timed_estimates:upper.length,
      within_1500_ms:within,fraction_within_of_sequence:within/received,
      passed_at_export:upper.length>=30 && within/received>=0.95};
}
