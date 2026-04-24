from typing import Any

from pydantic import BaseModel
from app.util.constants.constants import TimeFrameModel, TransactionStatusModel

class AboutRes(BaseModel):
    name: str
    description: str


class HealthRes(BaseModel):
    status: str = "ok"


class ServiceRes(BaseModel):
    status: str = "ok"
    payload: Any


class AppResponseModel(BaseModel):
    status: str = "ok"
    payload: Any

class UpdateDataModel(BaseModel):
    time_period: TimeFrameModel = TimeFrameModel.YEAR
    transaction_status: TransactionStatusModel

    def __hash__(self):
        return hash((type(self),) + tuple(self.__dict__.values()))
