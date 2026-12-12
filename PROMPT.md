# Stage 4 · Member top picks

Reconstructed requirements from the review sheet and manager conversation. This section records the implementation brief, not a transcript.

Build a Streamlit page for member ID lookups. On every submission, including repeated IDs, call a fresh `GET /recommendations/{user_id}`. Measure the HTTP request only, show `latency_ms` and display all ten rows in API order with visible, unchanged `title_id`, `title_name` and `primary_genre`. Report malformed or duplicate IDs and identify missing rows. Clear prior results on errors.

Use the training-period events from 17 August through 9 November 2026 to exclude watched titles. Review the new release for members with a majority of its primary genre. Verify P95 below 50 ms across the 24 ordered calls. Provide the local page URL, startup commands, assumptions and unverified items. The Zero submission format is a GitHub link.

See [README.md](README.md) and [GUIA_ZERO.md](GUIA_ZERO.md) for the resulting design and evidence.

# Stage 3 · Top Picks API (historical brief)

Build `GET /recommendations/{user_id}` in our existing Netflix recommender repo. Read the attached JSON contract ([contract.json](contract.json)) and follow it exactly. Use the title tower to generate a vector from each title’s description and index all 300 titles in Qdrant, including `TT-0300`.

For a known member, use the member tower and Qdrant to return exactly 10 distinct titles, highest score first. Exclude anything the member played even once during training. For an unknown member, return HTTP 404 with the requested `user_id` and a `detail` message.

Run the API and save two real responses in `saved_responses/`. For `known_member_200.json`, choose a genre-matched member from the review list whose top 10 includes `TT-0300`. For `unknown_member_404.json`, use an unknown ID. Check both status codes and validate both bodies against the contract.

## Previous exercise — training the two-tower model

Build a small two-tower recommender that has to beat the popular top 10.

Data: data/clean/train.csv and data/clean/holdout.csv, and the November 2026 catalog. Holdout is a member's last new catalog title; 585 of 598 members have one, and the others stay in train only.

Towers (one hidden layer each):
- Title tower: catalog features (genres, title type, maturity rating, runtime, release year) plus a learned 64-dimension vector per title.
- Member tower: the average features of the catalog titles the member watched, plus country, profile type, device and the number of watches.
- Both output 64-dimension vectors. Score = dot product plus one bias per title, which starts at log popularity.

Training rounds: validation is a member's last new catalog title in train (549 members). Tune hidden size (16, 32, 64), learning rate (0.003, 0.01), decay (0.1, 0.5, 1, 2) and epochs (up to 60, checked every 5) with 5 seeds each. Pick the setting and epoch with the best mean validation hit@10; NDCG@10 breaks ties. Log one run per setting (24 runs, mean of the 5 seeds) to W&B project "netflix-zero".

Check: the model recommends only unwatched catalog titles. Score hit@10 and NDCG@10 on holdout for seeds 0 to 4 (seed 0 is the model), next to the saved popular top 10 (which does not skip watched titles), popular unwatched titles and the favourite-genre rule (unwatched titles). The holdout has been scored in two final runs: 16 dimensions, then 64.
