"""
Canonical franchise names.

Basketball-Reference uses the team name of the season (e.g. "Charlotte Bobcats",
"New Orleans Hornets") and appends "*" to playoff teams. Everything in the app
keys on the current franchise name so that renamed / relocated teams line up
across seasons and with the logo/colour table in web/js/branding.js.
"""

# Historical or alternate name -> current franchise name (2010+ only).
# Note: the pre-2002 Charlotte Hornets were a different franchise (today's
# Pelicans), but that era is outside the data range so no special case is needed.
FRANCHISE_ALIASES = {
    "Charlotte Bobcats": "Charlotte Hornets",
    "New Orleans Hornets": "New Orleans Pelicans",
    "New Orleans/Oklahoma City Hornets": "New Orleans Pelicans",
    "New Jersey Nets": "Brooklyn Nets",
    "Los Angeles Clippers": "LA Clippers",
    "Seattle SuperSonics": "Oklahoma City Thunder",
}


def clean_name(name) -> str:
    """Strip whitespace and Basketball-Reference's playoff marker '*'."""
    return str(name).strip().rstrip("*").strip()


def franchise(name) -> str:
    """Map any team name (historical or current) to its current franchise name."""
    n = clean_name(name)
    return FRANCHISE_ALIASES.get(n, n)


def short_name(name) -> str:
    """Nickname for compact labels, e.g. 'Trail Blazers' -> 'Blazers'."""
    return franchise(name).split()[-1]
