# AI_Apocalypse
Computes the likelihood that major AI companies have share prices that fall by 50% in two years.  I did this by hand a year ago, and vibe coded the site to automate.  

See https://ai.mc4f.ee/ for both the computation output and explanation.  This site is available so that you can see the exact work behind it, but that is really Gemini's work product.

## Running it yourself

The site is self-hosted: a systemd timer runs `build_site.py` each weekday during market hours, and nginx serves the generated page. `SERVER.md` has the setup steps for an Ubuntu machine, and the `deploy/` folder has the timer, service, nginx and setup files.

- `build_site.py`: daily snapshot from Yahoo Finance option prices, plus the page and charts
- `backfill_history.py`: historical series from realized volatility, calibrated to the live option data
- `history.csv`, `history52.csv`, `skew_curve.csv`: the data, as of the last upload to this repository (the live site has the current data)

