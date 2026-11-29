from yaw_objective_v2 import select


def records():
    rows = []
    for candidate in range(5):
        for mixer in ["before", "after"]:
            for trial in range(4):
                rows.append(
                    dict(
                        strength=1.0,
                        candidate=candidate,
                        mixer=mixer,
                        trial=trial,
                        amplitude=0.4,
                        dwell=1,
                        p=2.5,
                        i=0.02,
                        d=0.01,
                        failed=trial == 0,
                        ground=False,
                        tilt=False,
                        rp_rms=0.1,
                        normalized_yaw_rms=1.0 if candidate == 0 else 0.9,
                        in_phase_response=0.5,
                        tail_yaw_rms=0.1,
                    )
                )
    return rows


def test_rejects_underresponse_new_failures_and_worse_tail():
    rows = records()
    for r in rows:
        if r["candidate"] == 1:
            r["in_phase_response"] = 0.0
        if r["candidate"] == 2:
            r["failed"] = r["trial"] == 1  # same count, different failed pair
        if r["candidate"] == 3:
            r["tail_yaw_rms"] = 0.2
    scores, selected = select(rows)
    assert [s["eligible"] for s in scores] == [True, False, False, False, True]
    assert selected["1.0"]["candidate"] == 4
    assert scores[1]["response_penalty"] > scores[0]["response_penalty"]
    assert scores[2]["newly_failed_penalty"] == 1.0


def test_baseline_wins_when_all_alternatives_add_failures():
    rows = records()
    for r in rows:
        if r["candidate"] != 0:
            r["failed"] = True
    scores, selected = select(rows)
    assert selected["1.0"]["candidate"] == 0
