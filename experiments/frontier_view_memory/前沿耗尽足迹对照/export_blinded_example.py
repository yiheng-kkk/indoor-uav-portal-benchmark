"""Prepare independently scored timestamps for the baseline-blinded illustrative case."""
import json

from score_footprint import MODES,ROOT,digest,inspect_footprints,mission_for,read


def main():
    blind=read(ROOT/"基线盲选收据.json")
    chosen=blind["example"]
    if chosen is None:
        return
    key=chosen["house_id"]
    scene=read(ROOT/"户型"/f"{key}.json")
    rooms=read(ROOT/"离线房区"/f"{key}.json")
    modes={}
    for mode in MODES:
        folder=ROOT/"逐架"/mode/f"{key}__frontier_return"
        m=mission_for(folder,scene,rooms)
        if m is None:
            modes[mode]={"raw_source_available":False}
            continue
        score=m.result()
        footprint=inspect_footprints(m,folder)
        requested=[e["step"] for e in m.events if e["event"]=="return_begin"]
        modes[mode]={"raw_source_available":True,
                     "raw_folder":str(folder.relative_to(ROOT)),
                     "phase_return_begin_s":requested[0]/120 if requested else None,
                     "score":score,"footprint":footprint,
                     "source_first_core_and_footprint":{f:digest(folder/f) for f in
                       ("footprint.jsonl.gz","native_plans.jsonl.gz")}}
    artifact={"example":chosen,"fixed_before_treatment_access":True,
              "room_annotation_file_sha256":digest(ROOT/"离线房区"/f"{key}.json"),"arms":modes}
    (ROOT/"盲选样例逐区与足迹.json").write_text(json.dumps(artifact,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
