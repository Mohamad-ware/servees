\# Data sources for config/morning.json and config/evening.json



Collected on 2026-11-26. Each value is marked \*\*SOURCED\*\* (published) or \*\*ESTIMATE\*\* (our reasoned assumption).



\## Economics



| Value | Status | Source |

|---|---|---|

| Fare 250,000 LBP per passenger inside administrative Beirut | SOURCED | Official MoPWT tariff set April 2026, reported by Al-Modon, 19 Nov 2026: https://www.almodon.com/economy/2026/11/19/ارتفاع-تعرفة-السرفيس-هل-تشتري-الدولة-باصات-لحماية-الركاب . Street rates of 300,000–400,000 LBP exist but have no official basis (union head, Al-Hadeel: https://alhadeel.net/article/881138/). |

| Fuel 2,242,000 LBP per 20 L of 95 octane, so 112,100 LBP per litre | SOURCED | Official price on 24 Nov 2026, reported by Daily Beirut: https://dailybeirut.com/en/lebanon-news/gasoline-diesel-prices-drop-lebanon-48000-lira/ and MTV Lebanon: https://www.mtv.com.lb/en/news/1760200 |

| 4 passenger seats | SOURCED (common knowledge) | Standard sedan; consistent with a private taxi costing 4 servees fares (1,000,000 vs 250,000 LBP). |

| 10.5 L/100 km | ESTIMATE | Average of typical city consumption for old Mercedes W124 (\~12 L/100 km) and recent Kia/Hyundai sedans (\~9 L/100 km). |

| Double fare ("servicein") for trips over 3 km | MODELLING RULE | Common practice for long or cross-city trips; the 3 km threshold is our choice. |



\## Map (both files)



| Value | Status | Source |

|---|---|---|

| 12 stops and their coordinates | ESTIMATE | Read from OpenStreetMap / Google Maps. |

| Road km, minutes without jam, minutes in a jam | ESTIMATE | Estimated from OpenStreetMap / Google Maps routes. Checked by us: every road is 1.05–1.6 times the straight-line distance, normal speeds 14–32 km/h, jam speeds 4–10 km/h. |

| Jam probabilities, evening | ESTIMATE | Calibrated on published Beirut peak-hour congestion (Advances in Transportation Studies 2019; MATEC Web of Conferences 2019). TODO: add full references. |

| Jam probabilities, morning | ESTIMATE + MODELLING RULE | Evening-style values lowered by 0.15, except roads touching the busiest hubs (Cola, Mazraa, Dora), so the two scenarios differ. |



\## Demand



| Value | Status | Source |

|---|---|---|

| Passengers per hour at each stop, and their destinations | ESTIMATE | City-wide rates estimated from World Bank Greater Beirut project (P160224) modal-share data (\~20% of motorised trips by shared taxi), with transport hubs (Cola, Dora) highest. |

| `lambda\_per\_hour` in our configs = city-wide rate x 0.1 | MODELLING RULE | The city-wide rate is shared by many servees; our single car sees about 10% of it. Without this, the car fills up instantly everywhere and the driver never has a real choice. |



All values were first proposed by an AI assistant (Gemini) and then checked by us; see AI\_USAGE.md.

