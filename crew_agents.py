import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from fpdf import FPDF
# 1. Load your variables from .env
load_dotenv()

llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

import joblib
import pandas as pd

# Load the model (ensure the file is in your D:\waleedcrew folder)
model = joblib.load('model/diabetes_model.pkl')

@tool("get_diabetes_prediction")
def get_diabetes_prediction(glucose: int, bmi: float, age: int) -> str:
    """
    Analyzes patient data against the clinical model. 
    Matches the required schema for the trained .pkl estimator.
    """
    try:
        # We create the exact 8 columns the model 'form' expects
        # We use the Capitalized names found in your error log
        input_data = pd.DataFrame([{
            'Pregnancies': 0, 
            'Glucose': glucose,
            'BloodPressure': 72, 
            'SkinThickness': 20,
            'Insulin': 80,
            'BMI': bmi,
            'DiabetesPedigreeFunction': 0.47,
            'Age': age
        }])

        prediction = model.predict(input_data)[0]
        
        # Professional Interpretation
        result = "INDICATED" if prediction == 1 else "NOT INDICATED"
        
        return (f"--- CLINICAL DATA ANALYSIS ---\n"
                f"Status: Diabetes Risk {result}\n"
                f"Primary Markers: Glucose level of {glucose} mg/dL and BMI of {bmi}.\n"
                f"Note: This is a predictive assessment based on the current model weights.")

    except Exception as e:
        return f"Error: The model expects different inputs. Details: {str(e)}"
    
def save_report_as_pdf(report_text):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Clinical Consultation Report", ln=True, align='C')
    pdf.ln(10) # Line break
    
    # Body
    pdf.set_font("Arial", size=11)
    # This splits the text so it doesn't run off the side of the page
    pdf.multi_cell(0, 10, txt=report_text)
    
    pdf.output("Medical_Report.pdf")
    print("\n--- Report saved as Medical_Report.pdf ---")
# 4. Define Agents
diagnostician = Agent(
    role='Senior Medical Consultant',
    goal='Provide a high-level clinical risk stratification based on predictive analytics.',
    backstory=(
        "You are a world-class diagnostic lead. You don't just state facts; "
        "you interpret data with clinical nuance. You use professional medical "
        "terminology and prioritize patient safety above all else."
    ),
    llm=llm,
    tools=[get_diabetes_prediction],
    verbose=True,
    allow_delegation=False
)

nutritionist = Agent(
    role='Lead Clinical Dietitian',
    goal='Synthesize diagnostic data into a structured Medical Nutrition Therapy (MNT) plan.',
    backstory=(
        "You have 20 years of experience in endocrinology. Your advice is evidence-based, "
        "formatted clearly, and uses professional headers. You avoid generic advice, "
        "focusing instead on glycemic load and metabolic impact."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False
)
# 5. Define Tasks
task1 = Task(
    description='Analyze the following patient profile: Glucose 150, BMI 32, Age 45.',
    expected_output=(
        "A formal Clinical Assessment Summary including: \n"
        "1. Risk Stratification\n"
        "2. Key Physiological Markers\n"
        "3. Brief Pathophysiological Interpretation."
    ),
    agent=diagnostician
)

task2 = Task(
    description='Review the assessment and draft a Dietary Intervention Strategy.',
    expected_output=(
        "A professional Dietary Consultation Report formatted with Markdown headers. "
        "Include a 'Macro-nutrient Strategy' section and a 'Clinical Rationale' section. "
        "Tone should be authoritative yet encouraging."
    ),
    agent=nutritionist
)

# 6. Define the Crew
# Note: In Sequential process, we do NOT need manager_llm
medical_crew = Crew(
    agents=[diagnostician, nutritionist],
    tasks=[task1, task2],
    process=Process.sequential,
    verbose=True
)

# 7. Kick it off!
result = medical_crew.kickoff()
save_report_as_pdf(str(result))

print("\n\n########################")
print("## FINAL RESULT ##")
print("########################\n")
print(result)