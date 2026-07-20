"""
generate_dataset.py
Generates a synthetic resume dataset for training the classifier.
Each row = one resume's text content + its true category label.

Run:
    python src/generate_dataset.py
"""

import random
import pandas as pd
import os

random.seed(42)

CATEGORIES = {
    "Data Science": {
        "skills": ["Python", "Pandas", "NumPy", "Scikit-learn", "TensorFlow", "Keras",
                   "Machine Learning", "Deep Learning", "Data Visualization", "SQL",
                   "Statistics", "NLP", "Computer Vision", "Power BI", "Matplotlib"],
        "roles": ["Data Scientist", "ML Engineer", "Data Analyst", "AI Researcher"],
        "tools": ["Jupyter Notebook", "Google Colab", "Tableau", "AWS SageMaker", "Git"],
        "summary": [
            "Experienced in building predictive models and analyzing large datasets.",
            "Passionate about extracting insights from data using statistical methods.",
            "Skilled in developing machine learning pipelines from raw data to deployment.",
            "Focused on solving business problems through data driven approaches."
        ]
    },
    "Web Development": {
        "skills": ["HTML", "CSS", "JavaScript", "React", "Node.js", "Express",
                   "MongoDB", "REST API", "Bootstrap", "TypeScript", "Redux",
                   "Next.js", "Tailwind CSS", "GraphQL", "PostgreSQL"],
        "roles": ["Frontend Developer", "Backend Developer", "Full Stack Developer", "Web Developer"],
        "tools": ["VS Code", "Git", "Postman", "Docker", "Figma"],
        "summary": [
            "Skilled in building responsive and scalable web applications.",
            "Experienced with modern JavaScript frameworks and REST API integration.",
            "Focused on writing clean, maintainable code for web platforms.",
            "Enjoys creating seamless user experiences across devices."
        ]
    },
    "Salesforce Developer": {
        "skills": ["Apex", "Lightning Web Components", "SOQL", "SOSL", "Flows",
                   "Triggers", "Visualforce", "Salesforce Admin", "Process Builder",
                   "Integration", "REST API", "Data Modeling", "Validation Rules"],
        "roles": ["Salesforce Developer", "Salesforce Administrator", "CRM Developer", "Salesforce Consultant"],
        "tools": ["VS Code", "SFDX", "Salesforce CLI", "Git", "Workbench"],
        "summary": [
            "Experienced in building custom Salesforce solutions using Apex and LWC.",
            "Skilled in designing scalable CRM data models and automation.",
            "Focused on optimizing business processes with Salesforce Flows.",
            "Enjoys solving complex business logic problems within the Salesforce platform."
        ]
    },
    "HR": {
        "skills": ["Recruitment", "Onboarding", "Payroll", "Employee Engagement",
                   "Performance Management", "HRIS", "Conflict Resolution",
                   "Talent Acquisition", "Labor Law", "Training and Development"],
        "roles": ["HR Executive", "Talent Acquisition Specialist", "HR Manager", "People Operations"],
        "tools": ["Workday", "SAP SuccessFactors", "Excel", "Zoho People", "LinkedIn Recruiter"],
        "summary": [
            "Experienced in managing end to end recruitment cycles.",
            "Skilled in employee engagement and organizational development.",
            "Focused on building positive workplace culture and retention strategies.",
            "Enjoys aligning HR practices with overall business goals."
        ]
    },
    "Digital Marketing": {
        "skills": ["SEO", "Google Ads", "Content Marketing", "Social Media Marketing",
                   "Email Marketing", "Google Analytics", "PPC", "Marketing Automation",
                   "Copywriting", "Brand Strategy", "A/B Testing"],
        "roles": ["Digital Marketing Executive", "SEO Specialist", "Content Strategist", "Marketing Analyst"],
        "tools": ["Google Analytics", "SEMrush", "Mailchimp", "HubSpot", "Canva"],
        "summary": [
            "Experienced in driving organic growth through SEO and content strategy.",
            "Skilled in running paid campaigns and analyzing performance metrics.",
            "Focused on building brand presence across digital channels.",
            "Enjoys crafting data driven marketing campaigns that convert."
        ]
    },
    "DevOps": {
        "skills": ["Docker", "Kubernetes", "Jenkins", "CI CD", "AWS", "Azure",
                   "Terraform", "Ansible", "Linux", "Bash Scripting", "Monitoring",
                   "Git", "Infrastructure as Code"],
        "roles": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer", "Infrastructure Engineer"],
        "tools": ["Jenkins", "Kubernetes", "Terraform", "Prometheus", "Grafana"],
        "summary": [
            "Experienced in automating deployment pipelines and infrastructure management.",
            "Skilled in container orchestration and cloud native architectures.",
            "Focused on improving system reliability and deployment speed.",
            "Enjoys building CI CD pipelines that reduce manual effort."
        ]
    }
}

NAMES = ["Aarav", "Priya", "Rohan", "Sneha", "Karan", "Isha", "Vikram", "Ananya",
         "Rahul", "Neha", "Aditya", "Pooja", "Arjun", "Divya", "Sameer", "Kavya"]

EDUCATION = [
    "B.Tech in Computer Science", "B.E in Information Technology",
    "MBA in Human Resources", "B.Sc in Data Science",
    "M.Tech in Computer Engineering", "BCA", "MCA",
    "B.Com", "B.Tech in Electronics"
]


def generate_resume_text(category):
    data = CATEGORIES[category]
    name = random.choice(NAMES)
    role = random.choice(data["roles"])
    edu = random.choice(EDUCATION)
    summary = random.choice(data["summary"])
    skills = random.sample(data["skills"], k=min(7, len(data["skills"])))
    tools = random.sample(data["tools"], k=min(3, len(data["tools"])))
    years = random.randint(0, 6)

    resume_text = f"""
    {name} - {role}
    Education: {edu}
    Summary: {summary}
    Experience: {years} years of experience working as a {role}.
    Skills: {', '.join(skills)}
    Tools: {', '.join(tools)}
    """
    return resume_text.strip()


def build_dataset(samples_per_category=80):
    rows = []
    for category in CATEGORIES:
        for _ in range(samples_per_category):
            text = generate_resume_text(category)
            rows.append({"resume_text": text, "category": category})
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    df = build_dataset(samples_per_category=80)
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "resumes.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} synthetic resumes across {len(CATEGORIES)} categories.")
    print(f"Saved to {out_path}")
    print(df["category"].value_counts())
