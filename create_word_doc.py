from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

title = doc.add_heading('Machine Learning Project - Viva Notes', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading('1. Machine Learning Asal Mein Kya Hai?', level=2)
doc.add_paragraph('Aam computer program mein hum computer ko Rules batate hain. Lekin Machine Learning mein hum rules nahi batate, hum computer ko Experience (Data) dete hain.')
doc.add_paragraph('Humne ek bachay (AI Model) ko 7,000 purane customers ki history parhai. Humne usay bataya ke "Dekho, jo log mahnga internet lagwate hain aur unki sim nayi hoti hai, woh aksar network chorh dete hain". Bachay ne yeh saara pattern apne dimagh mein bitha liya.')

doc.add_heading('2. Humne Konsa Model Use Kiya Hai?', level=2)
doc.add_paragraph('Humne is project mein jo model use kiya hai uska naam hai Random Forest aur XGBoost. (Viva mein yeh naam zaroor yaad rakhna hai).')

doc.add_heading('3. Humne Konsi Technologies Use Ki Hain?', level=2)
doc.add_paragraph('1. Python', style='List Bullet')
doc.add_paragraph('2. Pandas & Scikit-Learn', style='List Bullet')
doc.add_paragraph('3. XGBoost', style='List Bullet')
doc.add_paragraph('4. Streamlit (Web App ke liye)', style='List Bullet')

doc.add_heading('4. Output Folder Ke Graphs Ka Matlab', level=2)

doc.add_heading('A. feature_importance (Bar Chart)', level=3)
doc.add_paragraph('Yeh batata hai ke tenure aur monthly charges sabse zyada asar daltay hain churn par.')

doc.add_heading('B. roc_curve (Line wala graph)', level=3)
doc.add_paragraph('Yeh graph model ki "Aqal" (Smartness) check karne ka tarika hai.')

doc.add_heading('5. Project Viva Mein Kaise Dikhana Hai? (Step-by-Step)', level=2)

doc.add_heading('1. Code Kaise Dikhana Hai? (VS Code)', level=3)
doc.add_paragraph('Sab se behtareen tareeqa yeh hai ke woh VS Code (Visual Studio Code) use kare. Apne computer mein VS Code open kare aur C:\\Users\\786 Computers\\ML_Project_Telecom_Churn wala folder select kar le.')

doc.add_heading('2. Dataset (Data) Kaise Dikhana Hai?', level=3)
doc.add_paragraph('Telco-Customer-Churn.csv file par double-click kare. Yeh file direct MS Excel mein open ho jayegi.')

doc.add_heading('3. Code Ko "Run" (Execute) Kaise Karna Hai?', level=3)
doc.add_paragraph('1. Command Prompt open karein aur type karein: cd "C:\\Users\\786 Computers\\ML_Project_Telecom_Churn"', style='List Number')
doc.add_paragraph('2. Wahan type karein: python churn_prediction.py', style='List Number')
doc.add_paragraph('3. Phir type karein: python model_building.py', style='List Number')
doc.add_paragraph('4. Live web app ke liye type karein: python -m streamlit run app.py', style='List Number')

doc.save('Viva_Notes_For_Friend.docx')
print("Word document 'Viva_Notes_For_Friend.docx' generated successfully!")
