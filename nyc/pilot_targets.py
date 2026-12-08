"""
Targets from NYC DOT, "Safer Charging, Safer Deliveries: Lessons from NYC DOT's Public E-Bike Charging Pilot" (2024).

HOURLY: share of transactions by hour of day (%), read by eye from the bar chart in Figure 3 (p. 21);
        approximate to about +/- 0.5 percentage points. Swapping vendors only.
SITE_SHARE: share of each vendor's transactions by site (%), Figure 6 (p. 24); exact as printed.
"""
import numpy as np

HOURLY = {
    "Swobbee":   [2.3, 0.8, 0.7, 0.5, 0.3, 0.0, 0.5, 1.4, 1.7, 2.6, 4.5, 5.3, 5.0, 5.5, 6.2, 7.6, 8.7, 8.3, 8.2, 7.0, 7.3, 7.4, 5.1, 3.2],
    "PopWheels": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 1.4, 3.0, 3.4, 7.7, 8.6, 6.0, 6.8, 7.5, 5.7, 8.0, 9.7, 6.0, 4.4, 6.3, 9.0, 3.6, 1.4],
}
SITE_SHARE = {
    "Swobbee":   {"Cooper Square": 67, "Essex Market": 23, "Plaza de las Americas": 9, "Brooklyn Army Terminal": 1},
    "PopWheels": {"Cooper Square": 52, "Essex Market": 20, "Plaza de las Americas": 25, "Brooklyn Army Terminal": 3},
}


def hourly_pilot(h0=9, h1=23):
    """Average of the two swapping vendors, restricted to hours h0..h1 and renormalized to 100."""
    a = np.mean([HOURLY[k] for k in HOURLY], 0)[h0:h1 + 1]
    return 100 * a / a.sum()


def hourly_model(by_period, h0=9):
    """30-min periods from 9:00 -> hourly shares (%) for hours 9..23."""
    b = np.asarray(by_period, float); h = b.reshape(-1, 2).sum(1)
    return 100 * h / h.sum()
