"""Builds the final PDF report from the outputs of tasks 1-4."""
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from PIL import Image as PI
from common import FIG, OUT, ROOT

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#1f3b73"), fontSize=17)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#1f3b73"), fontSize=13)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14)
S = []
def p(t, st=B): S.append(Paragraph(t, st))
def bl(items):
    for i in items: p("&bull; " + i)
def img(name, w=16.5):
    im = PI.open(FIG / name); h = w * im.height / im.width
    S.append(Image(str(FIG / name), width=w*cm, height=h*cm)); S.append(Spacer(1, 6))
def tbl(df):
    data = [list(df.columns)] + df.astype(str).values.tolist()
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1f3b73")), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.4, colors.grey), ("FONTSIZE", (0,0), (-1,-1), 8.5),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#eef2fa")])]))
    S.append(t); S.append(Spacer(1, 8))

# Cover
S.append(Spacer(1, 5*cm))
p("Customer Churn Analysis and Prediction", ParagraphStyle("T", parent=H1, fontSize=26, leading=32))
p("Data Analysis Internship - SaiKet Systems", H2)
p("Intern: Preeti Shelligeri<br/>Dataset: Telco Customer Churn (7,043 customers, 21 columns)<br/>Tasks completed: 1 (Cleaning), 2 (EDA), 3 (Segmentation), 4 (Prediction Model)<br/>Tools: Python, pandas, seaborn, matplotlib, scikit-learn, SciPy")
S.append(PageBreak())

p("Executive Summary", H1)
bl(["<b>26.5%</b> of customers churned (1,869 of 7,043) - roughly 1 in 4.",
    "Churn is driven mainly by <b>contract type</b> (month-to-month 42.7% vs two-year 2.8%), <b>tenure</b> (0-12 months: 47.4% vs 49+ months: 9.5%), <b>payment method</b> (electronic check 45.3%) and <b>fibre-optic internet</b> (41.9%).",
    "Senior citizens (41.7%) and customers without partner/dependents churn far more; gender has no effect (26.9% vs 26.2%).",
    "The most critical segment - <b>new, month-to-month customers with bills above 70</b> - has a <b>69%</b> churn rate (856 customers).",
    "Logistic Regression reaches <b>ROC-AUC 0.84</b>; the class-balanced version catches <b>78%</b> of churners (recall) with 74% accuracy."])
S.append(PageBreak())

p("Task 1: Data Cleaning and Preprocessing", H1)
p("<b>Missing values.</b> The file has no explicit NaN cells, but <font face='Courier'>TotalCharges</font> was stored as text and contained 11 blank strings. After numeric conversion these became missing. All 11 customers have <b>tenure = 0</b> (new sign-ups, not yet billed), so the missing value was imputed with <b>0</b> rather than a mean/median, which would be illogical for them. No duplicate customer IDs were found.")
p("<b>Category tidying.</b> 'No phone service' and 'No internet service' were merged into 'No' for the seven add-on columns because PhoneService and InternetService already carry that information. SeniorCitizen was converted from 0/1 to No/Yes for consistent encoding, and a binary target Churn_flag was created.")
p("<b>One-hot encoding.</b> 16 categorical columns were encoded with <font face='Courier'>pd.get_dummies(drop_first=True)</font> (avoids the dummy-variable trap), producing a fully numeric table of 7,043 rows x 24 columns used for modelling.")
S.append(PageBreak())

p("Task 2: Exploratory Data Analysis", H1)
p("Overall churn rate", H2); img("eda_01_churn_rate.png", 14)
p("Customer distribution by demographics", H2); img("eda_02_demographics.png")
bl(["Gender makes no real difference. Senior citizens churn at 41.7% vs 23.6%.",
    "Customers with no partner (33.0%) or no dependents (31.3%) churn about twice as often as those with them (19.7% / 15.5%)."])
p("Tenure distribution", H2); img("eda_03_tenure.png", 14)
bl(["Bimodal: many customers leave early, and a large loyal group stays 60+ months. Churned customers average 18.0 months vs 37.6 for retained."])
p("Contract type and payment method", H2); img("eda_04_contract_payment.png")
bl(["Month-to-month churn is 42.7% vs 11.3% (one year) and 2.8% (two year). Chi-square p &lt; 1e-250.",
    "Electronic-check users churn at 45.3%, about 3x the automatic-payment methods (15-17%). Chi-square p &lt; 1e-139."])
p("Charges, internet service and correlations", H2); img("eda_05_charges_internet.png", 14); img("eda_06_correlation.png", 9)
bl(["Fibre-optic customers churn at 41.9% (DSL 19.0%, no internet 7.4%), and churners tend to have higher monthly charges.",
    "Tenure and TotalCharges correlate strongly (expected - total bill grows with time)."])
S.append(PageBreak())

p("Task 3: Customer Segmentation", H1)
p("Customers were segmented by tenure (0-12, 13-24, 25-48, 49-72 months), monthly charges (low &lt;=35, medium 35-70, high &gt;70) and contract type.")
img("seg_01_churn_by_segment.png")
img("seg_02_tenure_contract_heatmap.png", 11)
t3 = pd.DataFrame({"Segment": ["High-risk: new, month-to-month, high bill", "At-risk: new, month-to-month", "Core / Other", "Loyal: long tenure, contracted"],
                   "Customers": [856, 1138, 2360, 2689], "Churn %": [69.0, 38.0, 28.0, 6.9], "Avg monthly": [83.1, 39.5, 67.6, 67.1]})
tbl(t3)
bl(["Churn falls steadily with tenure (47.4% to 9.5%) and rises with price (10.9% to 35.4%).",
    "A new month-to-month customer has a 51.4% chance of churning; the same tenure on a one- or two-year contract is 10.5% / 0%.",
    "The loyal, contracted segment (38% of customers) churns only 6.9% and is the stable revenue base."])
S.append(PageBreak())

p("Task 4: Churn Prediction Model", H1)
p("Data was split 80/20 (stratified, random_state=42). Features were standardised for Logistic Regression. Three models were compared and validated with 5-fold cross-validation (ROC-AUC).")
tbl(pd.read_csv(OUT / "task4_model_comparison.csv"))
bl(["<b>Logistic Regression</b> is the best baseline: highest accuracy (80.7%) and CV-AUC 0.845.",
    "Churners are only 26.5% of data, so accuracy hides missed churners (recall 56%). The <b>balanced</b> model raises recall to <b>78%</b> at the cost of precision (50.5%) - the better choice when losing a customer costs more than a retention offer.",
    "Random Forest gave no meaningful improvement (AUC 0.842), so the simpler, interpretable logistic model is preferred."])
img("model_01_confusion.png", 8); img("model_02_roc.png", 9); img("model_03_coefficients.png", 12)
p("Key drivers", H2)
bl(["<b>Raise churn risk:</b> fibre-optic internet, electronic-check payment, streaming add-ons, multiple lines.",
    "<b>Lower churn risk:</b> longer tenure, two-year/one-year contracts, no internet service, online security.",
    "Note: MonthlyCharges shows a negative coefficient only because it is strongly correlated with InternetService, TotalCharges and the streaming add-ons; its standalone effect (EDA) is positive."])
S.append(PageBreak())

p("Conclusion and Recommendations", H1)
bl(["<b>Move month-to-month customers to annual contracts</b> with a discount or free add-on - the single biggest lever (42.7% to 11.3%).",
    "<b>Run a 90-day onboarding programme</b> for new customers; nearly half of 0-12 month customers leave.",
    "<b>Promote automatic payments</b> (small bill credit) to electronic-check users (45.3% churn).",
    "<b>Investigate fibre-optic service quality and pricing</b> - 41.9% churn suggests a value or reliability problem.",
    "<b>Bundle online security / tech support</b> into plans; they correlate with lower churn.",
    "<b>Target the 856 high-risk customers</b> (69% churn) first, using the model's predicted probabilities to prioritise outreach.",
    "Offer family/partner plans, as customers without partners or dependents churn about twice as often."])
p("Limitations: the data is a single snapshot, so results show association, not causation; the model should be re-validated on new data before deployment.")
SimpleDocTemplate(str(ROOT / "Customer_Churn_Analysis_Report.pdf"), pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm,
                  title="Customer Churn Analysis and Prediction").build(S)
print("done")
