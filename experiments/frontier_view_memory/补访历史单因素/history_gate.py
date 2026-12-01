"""The sole policy intervention sits between native exhaustion and the common footprint query."""
from footprint import bin_cell,planner_class

MODES=("retain","reset")


def keep_only_current_sample(visit, step):
    """Clear the active visits and restore exactly the current already-logged eligible sample."""
    assert visit.latest is not None
    stamp,x,y,valid=visit.latest
    assert stamp==step
    if valid:
        # The frozen planner sampled this current state immediately before the
        # C++ call. Preserve the same physical sample without logging it twice.
        assert visit.last_sample_step==step
    visit.buckets.clear()
    visit.covered.clear()
    visit.checked.clear()
    visit.sample_count=0
    visit.last_sample_step=-1
    if valid:
        times,locations=visit.buckets[bin_cell(x,y)]
        times.append(stamp)
        locations.append((x,y))
        visit.sample_count=1
        visit.last_sample_step=stamp


def history_planner(mode,native,visit,emit_native,emit_footprint):
    assert mode in MODES
    first_seen=False

    def gated(row):
        nonlocal first_seen
        if row["event"]=="select" and row["none_reason"]=="upstream_no_frontier" and not first_seen:
            first_seen=True
            before=visit.sample_count
            if mode=="reset":
                keep_only_current_sample(visit,row["step"])
            step,x,y,valid=visit.latest
            assert step==row["step"]
            emit_footprint({"event":"history_gate","step":step,
                "mode":mode,"reset_applied":mode=="reset","actual_xy":[x,y],
                "height_band_eligible":valid,"active_samples_before":before,
                "active_samples_after":visit.sample_count,"unchanged_map_revision":visit.revision})
        emit_native(row)
    return planner_class("nearest",native,visit,gated,emit_footprint)
