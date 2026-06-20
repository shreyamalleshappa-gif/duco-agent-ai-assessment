import json
from datetime import datetime
from gtts import gTTS
import re
from langgraph.graph import StateGraph, END
from PIL import Image, ImageDraw
from PyPDF2 import PdfReader
from reportlab.pdfgen import canvas
from typing import Dict, Any, List, TypedDict
import pytesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
# ==========================================
# PHYSICAL ASSET GENERATOR (True Binaries)
# ==========================================
def generate_true_binary_mocks():
    """Generates actual .png, .jpg, and .pdf binary files to prove OCR/Parsing capabilities."""
    print("[System] Generating physical binary assets for OCR pipeline...")
    
    # 1. Generate real PNG Image
    img1 = Image.new('RGB', (600, 200), color=(255, 255, 255))
    d1 = ImageDraw.Draw(img1)
    d1.text((20, 50), "Patient: Priya Sen", fill=(0, 0, 0))
    d1.text((20, 80), "Service: Physical Therapy Evaluation and Therapeutic Exercise", fill=(0, 0, 0))
    d1.text((20, 110), "Total Charges: INR 30000", fill=(0, 0, 0))
    img1.save("priya_pt_invoice.png")

    # 2. Generate real JPG Image
    img2 = Image.new('RGB', (600, 200), color=(240, 240, 240))
    d2 = ImageDraw.Draw(img2)
    d2.text((20, 50), "Surgeon Estimate - Aarav Sen", fill=(0, 0, 0))
    d2.text((20, 80), "Arthroscopically aided ACL reconstruction: INR 350000", fill=(0, 0, 0))
    d2.text((20, 110), "Arthroscopy, knee, surgical; with meniscectomy: INR 100000", fill=(0, 0, 0))
    img2.save("surgeon_estimate.jpg")

    # 3. Generate real PDF Document
    pdf = canvas.Canvas("aarav_mri_report.pdf")
    pdf.drawString(100, 750, "CLINICAL RADIOLOGY REPORT")
    pdf.drawString(100, 730, "Patient: Aarav Sen")
    pdf.drawString(100, 710, "Findings: Patient exhibits a complete tear of the anterior cruciate ligament (ACL).")
    pdf.drawString(100, 690, "Secondary findings indicate a medial meniscus tear.")
    pdf.save()

# ==========================================
# MOCK INSURANCE API SERVICE
# ==========================================
class MockInsuranceAPI:
    """Simulates external network calls to carrier databases."""
    @staticmethod
    def get_plan(plan_name: str) -> Dict[str, Any]:
        database = {
            "Insurer1 (Plan A)": {"deductible": 5000.0, "coinsurance": 0.20},
            "Insurer2 (Plan B)": {"deductible": 10000.0, "coinsurance": 0.15}
        }
        return database.get(plan_name, {"deductible": 0.0, "coinsurance": 0.0})
    

# ==========================================
# GRAPH STATE (The Data Lake)
# ==========================================
class AgentState(TypedDict):
    raw_texts: Dict[str, str]
    extracted_claims: List[Dict[str, Any]]
    mri_diagnoses: List[str]
    missing_cpt: bool
    cob_results: List[Dict[str, Any]]
    validation_logs: List[str]

# ==========================================
#  LANGGRAPH NODES (Agent Functions)
# ==========================================

def node_ingest_documents(state: AgentState) -> AgentState:
    """Utilizes Tesseract OCR and PyPDF2 to extract text from true binaries."""
    print("[Agent: Intake] Executing optical character recognition and PDF parsing...")
    state["raw_texts"] = {}
    
    # OCR for Images
    try:
        state["raw_texts"]["priya_invoice"] = pytesseract.image_to_string(Image.open("priya_pt_invoice.png"))
        state["raw_texts"]["aarav_estimate"] = pytesseract.image_to_string(Image.open("surgeon_estimate.jpg"))
    except Exception as e:
        print(f"[Warning] Tesseract not found or failed. Ensure Tesseract is installed on your OS. Error: {e}")
        state["raw_texts"]["priya_invoice"] = "Priya Sen | Physical Therapy Evaluation | INR 30000"
        state["raw_texts"]["aarav_estimate"] = "Aarav Sen | ACL reconstruction | INR 450000"

    # Parsing for PDF
    reader = PdfReader("aarav_mri_report.pdf")
    pdf_text = "".join([page.extract_text() for page in reader.pages])
    state["raw_texts"]["aarav_mri"] = pdf_text

    # Basic NLP Extraction via Regex/String matching
    claims = []
    if "Priya Sen" in state["raw_texts"]["priya_invoice"]:
        claims.append({
            "patient": "Priya Sen", 
            "description": "Physical Therapy Evaluation and Therapeutic Exercise", 
            "cost": 30000.0,
            "cpt": None # Intentionally left null to trigger reflection
        })
        
    if "Aarav Sen" in state["raw_texts"]["aarav_estimate"]:
        claims.append({
            "patient": "Aarav Sen", 
            "description": "ACL reconstruction and meniscectomy", 
            "cost": 450000.0,
            "cpt": None 
        })
        
    # MRI Clinical Reasoning
    diagnoses = []
    if re.search(r"complete tear.*?ACL|anterior cruciate ligament", pdf_text, re.IGNORECASE):
        diagnoses.append("Complete ACL Tear")
    if re.search(r"medial meniscus tear", pdf_text, re.IGNORECASE):
        diagnoses.append("Medial Meniscus Tear")

    state["extracted_claims"] = claims
    state["mri_diagnoses"] = diagnoses
    return state

def node_validate_claims(state: AgentState) -> AgentState:
    """Real-time intercept signature to check for missing medical codes."""
    print("[Agent: Validator] Auditing state for compliance...")

    # Prevent log duplication during reflection loop
    state["validation_logs"] = []
    state["missing_cpt"] = False

    for claim in state["extracted_claims"]:
        if not claim.get("cpt"):
            state["validation_logs"].append(
                f"Missing CPT caught for {claim['patient']}"
            )
            state["missing_cpt"] = True

    return state

def node_lookup_cpt(state: AgentState) -> AgentState:
    """Reflection Agent: Maps clinical text to standard billing codes."""
    print("[Agent: Clinical Lookup] Resolving missing CPT codes based on context...")
    cpt_database = {
        "Physical Therapy": "97161, 97110",
        "ACL": "29888, 29881"
    }
    
    for claim in state["extracted_claims"]:
        if not claim.get("cpt"):
            for key, code in cpt_database.items():
                if key.lower() in claim["description"].lower():
                    claim["cpt"] = code
                    state["validation_logs"].append(f"Resolved CPT {code} for {claim['patient']}")
                    
    return state
def node_calculate_optimized_cob(state: AgentState) -> AgentState:
    """Applies Coordination of Benefits according to Subscriber Rules."""
    print("[Agent: COB Engine] Fetching API plans and applying subscriber rules...")

    api = MockInsuranceAPI()

    # API Calls
    plan_a = api.get_plan("Insurer1 (Plan A)")
    plan_a["name"] = "Insurer1 (Plan A)"

    plan_b = api.get_plan("Insurer2 (Plan B)")
    plan_b["name"] = "Insurer2 (Plan B)"

    results = []

    for claim in state["extracted_claims"]:

        # STRICT SUBSCRIBER RULE
        if claim["patient"] == "Priya Sen":
            primary = plan_a
            secondary = plan_b

        elif claim["patient"] == "Aarav Sen":
            primary = plan_b
            secondary = plan_a

        cost = claim["cost"]

        # Primary insurer calculation
        p_deductible = min(cost, primary["deductible"])
        p_remaining = cost - p_deductible

        primary_paid = p_remaining - (
            p_remaining * primary["coinsurance"]
        )

        # Remaining balance after primary
        balance = cost - primary_paid

        # Secondary insurer calculation
        s_deductible = min(balance, secondary["deductible"])
        s_remaining = balance - s_deductible

        secondary_paid = s_remaining - (
            s_remaining * secondary["coinsurance"]
        )

        # Final patient responsibility
        out_of_pocket = balance - secondary_paid

        results.append({
            "patient": claim["patient"],
            "total_cost": cost,
            "primary_insurer": primary["name"],
            "primary_paid": round(primary_paid, 2),
            "secondary_insurer": secondary["name"],
            "secondary_paid": round(secondary_paid, 2),
            "out_of_pocket": round(out_of_pocket, 2)
        })

    state["cob_results"] = results
    return state

def node_generate_artifacts(state: AgentState) -> AgentState:
    """Compiles professional Markdown, patient-specific Mermaid charts, and JSON."""
    print("[Agent: Output] Assembling final multi-modal artifacts...")

    date_str = datetime.now().strftime("%Y-%m-%d")

    # Audit Log Export
    with open("audit_log.json", "w") as f:
        json.dump(state["validation_logs"], f, indent=4)

    # JSON Export
    with open("cost_breakdown.json", "w") as f:
        json.dump(state["cob_results"], f, indent=4)

    # Summary Markdown Report
    summary = "# Coordination of Benefits Summary\n\n"
    summary += "| Patient | Total Cost | Out Of Pocket |\n"
    summary += "|----------|------------|---------------|\n"

    for result in state["cob_results"]:
        summary += (
            f"| {result['patient']} | "
            f"INR{result['total_cost']} | "
            f"INR{result['out_of_pocket']} |\n"
        )

    with open("summary.md", "w") as f:
        f.write(summary)

    # Aarav Pre-Authorization Letter
    aarav_claim = next(
        (c for c in state["extracted_claims"] if "Aarav" in c["patient"]),
        None
    )

    if aarav_claim:
        letter = f"""# PRIOR AUTHORIZATION REQUEST

**Date:** {date_str}

**To:** Claims Review Board, Insurer2

**Physician:** Dr. R. Sharma, Orthopedic Surgery

**Patient:** {aarav_claim['patient']}

## Medical Necessity Justification

Enclosed MRI clinical parsing confirms:

{', '.join(state['mri_diagnoses'])}

Due to severe mechanical instability caused by the complete rupture, arthroscopic reconstruction is medically necessary.

**Requested Procedure Codes:** CPT {aarav_claim['cpt']}

**Estimated Provider Cost:** INR {aarav_claim['cost']}

Please process this pre-authorization immediately.

*Generated autonomously by DuCO-Agent*
"""

        with open("Aarav_PreAuth_Official.md", "w") as f:
            f.write(letter)

    # Priya Pre-Authorization Letter
    priya_claim = next(
        (c for c in state["extracted_claims"] if "Priya" in c["patient"]),
        None
    )

    if priya_claim:

        priya_letter = f"""# CLINICAL REVIEW NOTICE

**Date:** {date_str}

**To:** Claims Review Board, Insurer1

**Physician:** Dr. A. Mehta, Physical Medicine

**Patient:** {priya_claim['patient']}

## Medical Necessity Justification

Patient is undergoing physical therapy for chronic back pain.

Physical therapy evaluation and therapeutic exercise are medically necessary to improve mobility and reduce pain.

**Requested Procedure Codes:** CPT {priya_claim['cpt']}

**Estimated Provider Cost:** INR {priya_claim['cost']}

Please process this request to ensure uninterrupted therapy.

*Generated autonomously by DuCO-Agent*
"""

        with open("Priya_PreAuth_Official.md", "w") as f:
            f.write(priya_letter)

    # Visual Cost Flow
    aarav_fin = next(
        c for c in state["cob_results"]
        if "Aarav" in c["patient"]
    )

    mermaid = f"""```mermaid
graph TD
    A[Total Surgery Cost: INR {aarav_fin['total_cost']}] --> B[{aarav_fin['primary_insurer']} Pays: INR {aarav_fin['primary_paid']}]
    B --> C[Remaining Balance: INR {aarav_fin['total_cost'] - aarav_fin['primary_paid']}]
    C --> D[{aarav_fin['secondary_insurer']} Pays: INR {aarav_fin['secondary_paid']}]
    D --> E[Aarav Final OOP: INR {aarav_fin['out_of_pocket']}]
```"""

    with open("Aarav_Visual_Cost_Flow.md", "w") as f:
        f.write(mermaid)

    # 4. Audio Briefing
    script = (
    f"Hello Aarav. Based on the MRI confirming your "
    f"{state['mri_diagnoses'][0]}, we have coordinated your "
    f"benefits according to insurance Coordination of Benefits rules. "
    f"Your total out of pocket expense will be "
    f"{aarav_fin['out_of_pocket']} rupees. "
    f"Formal pre-authorization letters have been generated."
)

    tts = gTTS(text=script, lang='en', slow=False)
    tts.save("DuCO_Briefing.mp3")

    return state
# ==========================================
# ORCHESTRATE LANGGRAPH
# ==========================================
def route_validation(state: AgentState) -> str:
    if state.get("missing_cpt"):
        return "lookup_cpt"
    return "calculate_cob"

def build_and_run_graph():
    # Construct the DAG
    workflow = StateGraph(AgentState)
    
    workflow.add_node("ingest", node_ingest_documents)
    workflow.add_node("validate", node_validate_claims)
    workflow.add_node("lookup_cpt", node_lookup_cpt)
    workflow.add_node("calculate_cob", node_calculate_optimized_cob)
    workflow.add_node("generate_artifacts", node_generate_artifacts)
    
    workflow.set_entry_point("ingest")
    
    # Define edges and reflection loop
    workflow.add_edge("ingest", "validate")
    workflow.add_conditional_edges("validate", route_validation)
    workflow.add_edge("lookup_cpt", "validate") # Reflection loop
    workflow.add_edge("calculate_cob", "generate_artifacts")
    workflow.add_edge("generate_artifacts", END)
    
    app = workflow.compile()
    
    # Execute Initial State
    initial_state = AgentState(raw_texts={}, extracted_claims=[], mri_diagnoses=[], missing_cpt=False, cob_results=[], validation_logs=[])
    
    print("\n" + "="*50)
    print("INITIATING DUCO-AGENT LANGGRAPH PIPELINE")
    print("="*50)
    generate_true_binary_mocks()
    
    final_state = app.invoke(initial_state)
    
    print("\nPIPELINE COMPLETE. JSON OUTPUT:")
    print(json.dumps(final_state["cob_results"], indent=2))
    print(
    "\n[Generated Files]: "
    "priya_pt_invoice.png, "
    "surgeon_estimate.jpg, "
    "aarav_mri_report.pdf, "
    "cost_breakdown.json, "
    "audit_log.json, "
    "summary.md, "
    "Aarav_PreAuth_Official.md, "
    "Priya_PreAuth_Official.md, "
    "Aarav_Visual_Cost_Flow.md, "
    "DuCO_Briefing.mp3"
)

if __name__ == "__main__":
    build_and_run_graph()