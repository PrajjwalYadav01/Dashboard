# Logistics Operation Dashboard

An interactive Streamlit dashboard built on a logistics shipment dataset
(10,000 shipments), covering shipment volume, delivery performance, cost
breakdowns, client/warehouse activity, and ML-based predictions.

## Folder structure

```
logistics_dashboard/
├── app.py                          # Streamlit app
├── requirements.txt
├── data/
│   └── Logistics_raw_data.csv      # source data
└── README.md
```

## Run it locally

1. Make sure you have Python 3.9+ installed.
2. From this folder, install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the app:
   ```bash
   streamlit run app.py
   ```
4. Streamlit will open the dashboard at `http://localhost:8501` in your browser.

## What's inside

- **Sidebar filters** — date range, shipment type, transport mode, cargo type,
  warehouse, and client, with a working Reset Filters button. All tabs update
  live as you filter.
- **KPI row** — total shipments, total logistics cost, average cost per
  shipment, on-time delivery, average delay — all in compact Indian currency
  format (Lakh/Crore).
- **Overview tab** — shipment volume trend, logistics cost trend, on-time vs.
  delayed split, shipment type mix, cost by transport mode, plus an
  expander for cargo type mix and top trade routes.
- **Delivery Performance tab** — on-time rate by transport mode and shipment
  type, average delay by mode, delay-day distribution, shipment status, and
  customs clearance status.
- **Cost Analysis tab** — cost component breakdown, average/total cost by
  mode, cost by cargo type, monthly cost trend, top routes by cost, plus an
  advanced expander for the correlation heatmap and weight-vs-cost scatter.
- **Clients & Warehouses tab** — top clients and warehouse load by volume,
  payment status, and full performance tables (volume, cost, on-time rate)
  per client and per warehouse.
- **Data Explorer tab** — a curated set of key shipment fields by default,
  with a checkbox to reveal the full raw dataset, and a CSV download button.
- **Predictions tab** — a single form (Transport Mode, Shipment Type, Cargo
  Type, Service Type, Customs Clearance Required, Origin/Destination
  Country, plus an optional "Advanced" section for numeric details) that
  returns both a predicted logistics cost and a predicted delay risk from
  two Random Forest models (scikit-learn), trained on the historical
  dataset. A "Machine Learning Model Information" section below reports
  real, computed metrics for each model — including an honest note on why
  an exact "days of delay" prediction isn't shown (a model was tested for
  this and it performed worse than guessing the average, so it isn't
  exposed as a fake-precision number).

## Deploying (optional, for your placement portfolio)

The easiest free option is **Streamlit Community Cloud**:
1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub,
   and point it at `app.py` in your repo.
3. You'll get a public URL you can link in your resume/portfolio.
