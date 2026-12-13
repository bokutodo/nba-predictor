/* Plain-English explanations of every stat the model uses. */
window.GLOSSARY = [
  {
    "term": "True Shooting %",
    "abbr": "TS%",
    "desc": "The most complete shooting efficiency stat. It accounts for 2-pointers, 3-pointers, and free throws all in one number. A team with a high TS% is getting good value from every shot attempt.",
    "example": "League average is typically around 56–57%. Elite offenses hit 59%+.",
    "tv": true
  },
  {
    "term": "Offensive Rating",
    "abbr": "ORtg",
    "desc": "Points scored per 100 possessions. This removes pace from the equation — a fast team that scores a lot of points might look better than they are, but ORtg corrects for that.",
    "example": "A top-5 offense typically rates above 118. Below 110 is a concern.",
    "tv": true
  },
  {
    "term": "Defensive Rating",
    "abbr": "DRtg",
    "desc": "Points allowed per 100 possessions. Lower is better. The best defenses in history have posted DRtg below 105. Elite playoff teams usually hold opponents well below league average.",
    "example": "League average is ~115. Elite defenses: 108 or lower.",
    "tv": true
  },
  {
    "term": "Net Rating",
    "abbr": "NET",
    "desc": "Offensive Rating minus Defensive Rating. The single best predictor of team quality. A positive net rating means a team outscores opponents per 100 possessions when they're on the floor.",
    "example": "+8 or above is a championship-calibre pace. Negative = more losses than wins.",
    "tv": false
  },
  {
    "term": "Simple Rating System",
    "abbr": "SRS",
    "desc": "A measure of team strength that accounts for margin of victory and strength of schedule. Zero is exactly league average. Positive means better than average, negative means worse.",
    "example": "Championship teams typically post SRS above +6. Lottery teams sit below -3.",
    "tv": false
  },
  {
    "term": "Turnover Rate",
    "abbr": "TOV%",
    "desc": "Percentage of possessions that end in a turnover. Turnovers kill offenses — they're essentially free possessions handed to the other team. Lower is better for offense.",
    "example": "Good offenses keep this below 13%. Above 16% is a problem.",
    "tv": true
  },
  {
    "term": "Offensive Rebound %",
    "abbr": "ORB%",
    "desc": "The percentage of available offensive rebounds a team grabs. Strong offensive rebounding gives teams second-chance points and wears down defenses over a long series.",
    "example": "Elite offensive rebounding teams: above 30%. Average is around 23%.",
    "tv": true
  },
  {
    "term": "Net Rating Difference",
    "abbr": "NET DIFF",
    "desc": "The gap between the home team's net rating and the away team's net rating. This is one of the strongest single predictors of playoff game outcomes in this model.",
    "example": "A gap of +5 or more strongly favours the better-rated team.",
    "tv": false
  },
  {
    "term": "SRS Difference",
    "abbr": "SRS DIFF",
    "desc": "Home team SRS minus away team SRS. Combines margin of victory and schedule strength into one matchup number. Captures season-long dominance in a single figure.",
    "example": "An SRS gap of 4+ points historically corresponds to ~65% win probability.",
    "tv": false
  },
  {
    "term": "Offensive vs Defensive Edge",
    "abbr": "ORtg DIFF",
    "desc": "Compares the home team's offensive rating against the away team's defensive rating. A high number here means the home offense should thrive against this particular defense.",
    "example": "Home ORtg 120 vs Away DRtg 108 = a +12 offensive edge.",
    "tv": false
  },
  {
    "term": "SHAP Value",
    "abbr": "SHAP",
    "desc": "Shapley Additive Explanations — a method from game theory that shows how much each stat pushed the model's prediction toward one team or the other. Positive = helped home team. Negative = helped away team.",
    "example": "SHAP values here are in log-odds: +0.4 on SRS DIFF moves a 50% call to roughly 60% for the home team.",
    "tv": false
  },
  {
    "term": "Confidence level",
    "abbr": "CONF",
    "desc": "How certain the model is. High (>65%) means the stats strongly favour one team. Moderate (55–65%) means it's competitive. Toss-up (<55%) means both teams are evenly matched — anything can happen.",
    "example": "Toss-ups are common in the NBA playoffs. Even the 'wrong' team wins often.",
    "tv": false
  }
];
