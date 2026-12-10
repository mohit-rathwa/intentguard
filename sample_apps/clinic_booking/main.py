import os
from datetime import datetime, timezone
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Clinic Booking API", version="1.0.0")

DOCTORS: dict[int, dict] = {}
APPOINTMENTS: dict[int, dict] = {}
NEXT_APPT_ID = 1


def _seed_data() -> None:
    global NEXT_APPT_ID
    DOCTORS.clear()
    APPOINTMENTS.clear()
    DOCTORS[1] = {"id": 1, "name": "Dr. Mehta", "specialty": "Dental", "fee": "800.00"}
    DOCTORS[2] = {"id": 2, "name": "Dr. Rao", "specialty": "General", "fee": "500.00"}
    NEXT_APPT_ID = 1


_seed_data()


class DoctorOut(BaseModel):
    id: int
    name: str
    specialty: str
    fee: str


class AppointmentCreateRequest(BaseModel):
    doctor_id: int
    patient_id: str
    start_time: datetime


class AppointmentOut(BaseModel):
    id: int
    doctor_id: int
    patient_id: str
    start_time: str
    status: str


@app.get("/doctors", response_model=list[DoctorOut])
def list_doctors():
    return list(DOCTORS.values())


@app.post("/appointments", status_code=201, response_model=AppointmentOut)
def create_appointment(payload: AppointmentCreateRequest):
    global NEXT_APPT_ID
    if payload.doctor_id not in DOCTORS:
        raise HTTPException(status_code=404, detail="Doctor not found")

    appt = {
        "id": NEXT_APPT_ID,
        "doctor_id": payload.doctor_id,
        "patient_id": payload.patient_id,
        "start_time": payload.start_time.astimezone(timezone.utc).isoformat(),
        "status": "confirmed",
    }
    APPOINTMENTS[NEXT_APPT_ID] = appt
    NEXT_APPT_ID += 1
    return appt


@app.get("/appointments/{appointment_id}", response_model=AppointmentOut)
def get_appointment(appointment_id: int):
    if appointment_id not in APPOINTMENTS:
        raise HTTPException(status_code=404, detail="Appointment not found")
    return APPOINTMENTS[appointment_id]


@app.delete("/appointments/{appointment_id}", response_model=AppointmentOut)
def cancel_appointment(
    appointment_id: int,
    x_role: str = Header(default="patient"),
    x_user_id: str = Header(default="patient-1"),
):
    if appointment_id not in APPOINTMENTS:
        raise HTTPException(status_code=404, detail="Appointment not found")
    APPOINTMENTS[appointment_id]["status"] = "cancelled"
    return APPOINTMENTS[appointment_id]


if os.getenv("APP_ENV") == "test":

    @app.post("/__test__/reset")
    def reset_test_state():
        _seed_data()
        return {"status": "reset"}
