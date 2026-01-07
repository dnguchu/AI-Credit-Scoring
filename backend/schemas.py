from pydantic import BaseModel, Field, EmailStr
from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from uuid import UUID

# --- User Schemas ---
class UserBase(BaseModel):
    email: EmailStr
    first_name: str
    last_name: str
    role: Optional[str] = "beneficiary"
    phone: Optional[str] = None
    tenant_id: Optional[str] = None
    clerk_user_id: str

class UserCreate(UserBase):
    pass

class UserResponse(UserBase):
    id: str
    created_at: Optional[str]
    is_active: bool

    class Config:
        from_attributes = True

# --- Beneficiary Schemas ---
class Address(BaseModel):
    street: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None
    country: Optional[str] = "Kenya"

class BeneficiaryBase(BaseModel):
    beneficiary_code: str
    date_of_birth: Optional[str] = None
    gender: Optional[str] = None
    marital_status: Optional[str] = None
    education_level: Optional[str] = None
    address: Optional[Address] = {}
    monthly_income: float
    employment_type: int = Field(..., description="0: Unemployed, 1: Self-employed, 2: Salaried")
    employer_name: Optional[str] = None
    loan_repayment_status: int = Field(0, description="0: Bad, 1: Good")
    loan_tenure_months: int
    electricity_bill_paid_on_time: int = Field(0, description="0: No, 1: Yes")
    mobile_recharge_frequency: int = Field(..., ge=1, le=4)
    is_high_need: bool = False

class BeneficiaryCreate(BeneficiaryBase):
    user_id: Union[UUID, str] # Accept both UUID obj or string
    created_by: Union[UUID, str]

class BeneficiaryUpdate(BaseModel):
    monthly_income: Optional[float] = None
    employment_type: Optional[int] = None
    loan_repayment_status: Optional[int] = None
    address: Optional[Address] = None

class BeneficiaryResponse(BeneficiaryBase):
    id: str
    user_id: str
    created_at: str
    # Optional fields for response
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    email: Optional[EmailStr] = None
    
    class Config:
        from_attributes = True

# --- Score Schemas ---
class ScoreRequest(BaseModel):
    beneficiary_id: str
    triggered_by: str = "system"

class ScoreResponse(BaseModel):
    score: int
    risk_need_category: str
    explanation: str
    recommendations: List[str]
    feature_impacts: Dict[str, float]
    calculated_at: datetime = Field(default_factory=datetime.now)

class PredictionRequest(BaseModel):
    """For stateless predictions without DB persistence"""
    loan_repayment_status: int
    loan_tenure_months: int
    electricity_bill_paid_on_time: int
    mobile_recharge_frequency: int
    is_high_need: int
    age: int
    monthly_income: float
    employment_type: int