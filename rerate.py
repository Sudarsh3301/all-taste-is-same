"""Blind re-rating and short reviews for your own Letterboxd export.

App:        streamlit run rerate.py
Self-check: python rerate.py

Reads user_kafka01/watched.csv and ratings.csv.
Appends every answer to my_taste/taste_log.csv and never rewrites it.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

EXPORT = Path("user_kafka01")
LOG = Path("my_taste/taste_log.csv")
COLS = ["ts", "key", "name", "year", "uri", "old_rating", "new_rating",
        "quality", "know_crowd", "memory", "times_watched", "last_watched", "review",
        "queue", "position", "stratum", "seed", "session", "app_version"]
APP_VERSION = "2026-12-02.2"
BANDS = [0, 2.5, 3.5, 4.0, 5.0]  # old-rating strata: low, mid, 4, high
STARS = [x / 2 for x in range(1, 11)]
NOT_SEEN = "Not seen"
REPEAT_AFTER = timedelta(days=14)  # shorter gaps let memory of the first answer leak in
REPEAT_CAP = 10
TIMES = ["1", "2", "3", "4+"]
LAST = ["This year", "1-3 years ago", "3-10 years ago", "10+ years ago"]
MODES = ["Stratified by old rating", "Random rated", "Unrated watched", "Repeat check"]


def stratum(old):
    return "unrated" if pd.isna(old) else str(pd.cut([old], BANDS)[0])


def load_films(export=EXPORT):
    watched = pd.read_csv(export / "watched.csv")
    ratings = pd.read_csv(export / "ratings.csv")[["Name", "Year", "Rating"]]
    films = watched.merge(ratings, on=["Name", "Year"], how="left").drop_duplicates(["Name", "Year"])
    films["key"] = films["Name"] + " (" + films["Year"].astype(str) + ")"
    return films.rename(columns={"Letterboxd URI": "uri", "Rating": "old_rating"})


def load_log(path=LOG):
    if path.exists():
        return pd.read_csv(path, keep_default_na=False, dtype=str)
    return pd.DataFrame(columns=COLS)


def append(row, path=LOG):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists()
    pd.DataFrame([row], columns=COLS).to_csv(path, mode="a", header=header, index=False)


def build_queue(films, log, mode, now, seed=0):
    """Films still to rate in this mode. Already-logged films leave every first-pass queue."""
    counts = log["key"].value_counts()
    n = films["key"].map(counts).fillna(0)
    if mode == "Repeat check":
        if (counts >= 2).sum() >= REPEAT_CAP:
            return films.iloc[0:0]
        not_seen = set(log.loc[log["new_rating"] == NOT_SEEN, "key"])
        last = pd.to_datetime(log.groupby("key")["ts"].max())
        due = films["key"].map(last) <= now - REPEAT_AFTER
        pick = (n == 1) & due & ~films["key"].isin(not_seen)
        return films[pick].sample(frac=1, random_state=seed)
    fresh = films[n == 0]
    if mode == "Unrated watched":
        return fresh[fresh["old_rating"].isna()].sample(frac=1, random_state=seed)
    rated = fresh[fresh["old_rating"].notna()]
    if mode == "Stratified by old rating":
        # Round-robin across rating bands. Showing high ratings first would fake a
        # "nostalgia" drop through regression to the mean.
        shuffled = rated.sample(frac=1, random_state=seed)
        rank = shuffled.groupby(shuffled["old_rating"].map(stratum)).cumcount()
        return shuffled.assign(_r=rank).sort_values("_r", kind="stable").drop(columns="_r")
    return rated.sample(frac=1, random_state=seed)


def main():
    import streamlit as st

    st.set_page_config(page_title="Re-rate", page_icon="🎬", layout="centered")
    films, log = load_films(), load_log()
    st.session_state.setdefault("seed", int(datetime.now().timestamp()))
    skipped = st.session_state.setdefault("skipped", set())
    session = st.session_state.setdefault("session", datetime.now().strftime("%Y%m%d-%H%M%S"))
    mode = st.sidebar.radio("Queue", MODES)
    st.sidebar.caption(
        "Stratified: your rated films, mixed evenly across low, mid and high old ratings.\n\n"
        "Repeat check: films you re-rated 14+ days ago, rated again blind (max 10). "
        "This measures your own noise."
    )

    rate_tab, log_tab = st.tabs(["Rate", "Your log"])
    with rate_tab:
        queue = build_queue(films, log, mode, datetime.now(), st.session_state.seed)
        queue = queue[~queue["key"].isin(skipped)]
        st.caption(f"{len(queue)} films left in this queue")
        if queue.empty:
            st.info("Nothing left in this queue.")
        else:
            film = queue.iloc[0]
            st.subheader(film["key"])
            st.markdown(f"[Open on Letterboxd]({film['uri']})")
            st.caption("Your earlier rating and the Letterboxd average stay hidden. "
                       "Write the review before you read anyone else's.")
            with st.form(film["key"], clear_on_submit=True):
                rating = st.radio("Rating now", STARS + [NOT_SEEN], index=None, horizontal=True,
                                  format_func=lambda v: v if isinstance(v, str) else f"{v:g}★")
                quality = st.radio("How good is it, apart from how much you like it?", STARS,
                                   index=None, horizontal=True, format_func=lambda v: f"{v:g}★")
                know_crowd = st.checkbox("I already know roughly how Letterboxd rates it")
                memory = st.radio("How well do you remember it?", ["Clearly", "Partly", "Barely"],
                                  index=None, horizontal=True)
                first_pass = mode != "Repeat check"  # watch history does not change between passes
                times = last_seen = None
                if first_pass:
                    times = st.radio("How many times have you watched it?", TIMES,
                                     index=None, horizontal=True)
                    last_seen = st.radio("When did you last watch it?", LAST,
                                         index=None, horizontal=True)
                review = st.text_area(
                    "Your review (optional, in your own words)", height=160,
                    placeholder="What worked? What did not? What mood did it leave you in? "
                                "Would you watch it again?")
                left, right = st.columns(2)
                save = left.form_submit_button("Save", type="primary")
                skip = right.form_submit_button("Skip for now")
            if skip:
                skipped.add(film["key"])
                st.rerun()
            if save:
                seen = rating is not None and rating != NOT_SEEN
                if rating is None or (seen and (memory is None or quality is None or
                                                (first_pass and (times is None or last_seen is None)))):
                    st.warning("Answer every question above the review (only the review is optional).")
                else:
                    old = film["old_rating"]
                    append({
                        "ts": datetime.now().isoformat(timespec="seconds"), "key": film["key"],
                        "name": film["Name"], "year": film["Year"], "uri": film["uri"],
                        "old_rating": "" if pd.isna(old) else old, "new_rating": rating,
                        "quality": quality if seen else "", "know_crowd": know_crowd if seen else "",
                        "memory": memory or "", "times_watched": times or "",
                        "last_watched": last_seen or "", "review": review.strip(), "queue": mode,
                        "position": int(len(films) - len(queue)),
                        "stratum": stratum(old), "seed": st.session_state.seed,
                        "session": session, "app_version": APP_VERSION,
                    })
                    st.toast(f"Saved {film['key']}")
                    st.rerun()

    with log_tab:
        if log.empty:
            st.info("No entries yet.")
        else:
            st.caption("Looking at this tab before a repeat check can anchor you.")
            rated = log[log["new_rating"] != NOT_SEEN].copy()
            rated["new"] = pd.to_numeric(rated["new_rating"])
            rated["old"] = pd.to_numeric(rated["old_rating"], errors="coerce")
            first = rated.drop_duplicates("key")
            cols = st.columns(3)
            cols[0].metric("Films re-rated", len(first))
            delta = (first["new"] - first["old"]).dropna()
            if len(delta):
                cols[1].metric("Mean change vs earlier", f"{delta.mean():+.2f}★")
            pairs = rated.groupby("key")["new"].agg(list)
            pairs = pairs[pairs.str.len() >= 2]
            if len(pairs):
                rmse = ((pairs.str[0] - pairs.str[1]) ** 2).mean() ** 0.5
                cols[2].metric("Repeat noise (RMSE)", f"{rmse:.2f}★", f"{len(pairs)} films",
                               delta_color="off")
            st.dataframe(log[["ts", "key", "old_rating", "new_rating", "quality", "memory", "times_watched",
                              "last_watched", "review", "queue"]],
                         hide_index=True, use_container_width=True)


def _selfcheck():
    import tempfile

    films = pd.DataFrame({"Name": ["A", "B", "C"], "Year": [1990, 2000, 2010],
                          "uri": ["u1", "u2", "u3"], "old_rating": [5.0, None, 3.0]})
    films["key"] = films["Name"]
    now = datetime(2026, 12, 2, 12)
    empty = pd.DataFrame(columns=COLS)
    assert set(build_queue(films, empty, "Stratified by old rating", now)["Name"]) == {"A", "C"}
    bands = pd.DataFrame({"Name": list("pqrstu"), "old_rating": [5, 5, 5, 1, 1, 1]})
    bands["key"] = bands["Name"]
    first_two = build_queue(bands, empty, "Stratified by old rating", now, seed=3)["old_rating"][:2]
    assert sorted(first_two) == [1, 5]  # bands alternate, high ratings do not come first
    assert list(build_queue(films, empty, "Unrated watched", now)["Name"]) == ["B"]
    assert build_queue(films, empty, "Repeat check", now).empty
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "log.csv"
        append({"ts": (now - timedelta(days=15)).isoformat(), "key": "A", "new_rating": 4.5,
                "times_watched": "3", "last_watched": "10+ years ago"}, path)
        append({"ts": (now - timedelta(days=1)).isoformat(), "key": "C", "new_rating": 3.0}, path)
        log = load_log(path)
        assert list(log.columns) == COLS and log.loc[0, "times_watched"] == "3"
        assert build_queue(films, log, "Stratified by old rating", now).empty  # A and C are done
        assert list(build_queue(films, log, "Repeat check", now)["Name"]) == ["A"]  # only A is due
    if EXPORT.exists():
        real = load_films()
        assert len(real) > 0 and real["key"].is_unique
        print(f"export: {len(real)} films, {real['old_rating'].notna().sum()} rated")
    print("self-check ok")


if __name__ == "__main__":
    main() if "streamlit" in sys.modules else _selfcheck()
