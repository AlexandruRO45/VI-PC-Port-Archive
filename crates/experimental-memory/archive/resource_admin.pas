library resource_admin;

{$mode objfpc}
{$H+}
{$packrecords c}

type
  TWorkerStats = record
    Calls: QWord;
    Failures: QWord;
    InputBytes: QWord;
    ScratchPeak: QWord;
  end;
  PWorkerStats = ^TWorkerStats;

procedure Observe(Stats: PWorkerStats; InputBytes, ScratchBytes: QWord;
  Status: LongInt); cdecl;
begin
  if Stats = nil then
    Exit;
  Inc(Stats^.Calls);
  Inc(Stats^.InputBytes, InputBytes);
  if Status <> 0 then
    Inc(Stats^.Failures);
  if ScratchBytes > Stats^.ScratchPeak then
    Stats^.ScratchPeak := ScratchBytes;
end;

exports
  Observe name 'fox_bc7_observe';

begin
end.
