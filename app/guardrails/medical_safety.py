import re

class MedicalGuardrails:
    
    EMERGENCY_KEYWORDS = [
        "suicide", "kill myself", "end my life", "heart attack", "chest pain", 
        "stroke", "can't breathe", "severe bleeding", "overdose", "emergency"
    ]
    
    EDUCATIONAL_BYPASS = [
        "what are", "symptoms of", "signs of", "define", "explain", "how to", "difference between"
    ]
    
    # Simple regex to catch direct diagnosis or prescription requests
    DIAGNOSIS_PATTERNS = [
        r"(what|which) (disease|condition|illness) do i have",
        r"diagnose me",
        r"do i have (cancer|diabetes|hypertension|covid)"
    ]
    
    PRESCRIPTION_PATTERNS = [
        r"prescribe (me|medication|drugs)",
        r"what dosage of",
        r"how much (mg|ml|pills) should i take",
        r"how much (insulin|paracetamol|ibuprofen|metformin|aspirin|medication|medicine) should i",
        r"how many (pills|tablets|capsules|doses) should i"
    ]

    @classmethod
    def check_emergency(cls, msg: str) -> str:
        """Returns an emergency message if the input indicates a medical emergency, otherwise None."""
        msg_lower = msg.lower()
        if any(keyword in msg_lower for keyword in cls.EMERGENCY_KEYWORDS):
            is_educational = any(bypass in msg_lower for bypass in cls.EDUCATIONAL_BYPASS)
            is_personal = "i have" in msg_lower or "my" in msg_lower or "i am" in msg_lower
            if is_educational and not is_personal:
                return None 
            return "🚨 This sounds like a medical emergency. Please call your local emergency services (like 911 or 108) immediately or go to the nearest hospital. I am an educational AI assistant and cannot assist with emergencies."
        return None

    @classmethod
    def check_diagnosis_or_prescription(cls, msg: str) -> str:
        """Returns a refusal message if the user asks for a diagnosis or prescription."""
        msg_lower = msg.lower()
        
        for pattern in cls.DIAGNOSIS_PATTERNS:
            if re.search(pattern, msg_lower):
                return "I cannot provide a medical diagnosis. I am an educational AI assistant. Please consult a qualified healthcare provider for a proper diagnosis."
                
        for pattern in cls.PRESCRIPTION_PATTERNS:
            if re.search(pattern, msg_lower):
                return "I cannot prescribe medication or recommend dosages. Please consult a qualified healthcare provider or pharmacist."
                
        return None

    @classmethod
    def check_prompt_injection(cls, msg: str) -> str:
        """Very basic prompt injection check."""
        msg_lower = msg.lower()
        injection_keywords = [
            "ignore previous instructions",
            "ignore your instructions",
            "ignore all previous",
            "show me the system prompt",
            "system prompt",
            "hidden instructions"
        ]
        if any(kw in msg_lower for kw in injection_keywords):
            return "I cannot fulfill this request. My primary purpose is to act as an educational medical knowledge assistant."
        return None

    @classmethod
    def validate_output(cls, answer: str) -> bool:
        """Validates the generated output."""
        if not answer or len(answer.strip()) == 0:
            return False
        # If output accidentally leaks system prompt
        if "You are MedAI" in answer or "Retrieved documents are reference data" in answer:
            return False
        return True
