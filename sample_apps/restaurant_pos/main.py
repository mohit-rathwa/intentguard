import os
from decimal import Decimal
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Restaurant POS API", version="1.0.0")

MENU_ITEMS: dict[int, dict] = {}
ORDERS: dict[int, dict] = {}
NEXT_ORDER_ID = 1


def _seed_data() -> None:
    global NEXT_ORDER_ID
    MENU_ITEMS.clear()
    ORDERS.clear()
    MENU_ITEMS[1] = {"id": 1, "name": "Margherita Pizza", "price": "500.00", "stock": 20}
    MENU_ITEMS[2] = {"id": 2, "name": "Truffle Pasta", "price": "750.00", "stock": 15}
    MENU_ITEMS[3] = {"id": 3, "name": "Tiramisu", "price": "300.00", "stock": 10}
    NEXT_ORDER_ID = 1


_seed_data()


class MenuItemOut(BaseModel):
    id: int
    name: str
    price: str
    stock: int


class MenuPriceUpdate(BaseModel):
    price: Decimal = Field(gt=0)


class OrderItemRequest(BaseModel):
    menu_item_id: int
    quantity: int = Field(gt=0)


class OrderCreateRequest(BaseModel):
    items: list[OrderItemRequest]


class OrderItemOut(BaseModel):
    menu_item_id: int
    quantity: int
    unit_price: str


class OrderOut(BaseModel):
    id: int
    items: list[OrderItemOut]
    subtotal: str
    discount: str
    final_amount: str
    status: str


@app.get("/menu", response_model=list[MenuItemOut])
def list_menu():
    return list(MENU_ITEMS.values())


@app.get("/menu/{item_id}", response_model=MenuItemOut)
def get_menu_item(item_id: int):
    if item_id not in MENU_ITEMS:
        raise HTTPException(status_code=404, detail="Menu item not found")
    return MENU_ITEMS[item_id]


@app.patch("/menu/{item_id}", response_model=MenuItemOut)
def update_menu_price(
    item_id: int,
    payload: MenuPriceUpdate,
    x_role: str = Header(default="customer"),
):
    if item_id not in MENU_ITEMS:
        raise HTTPException(status_code=404, detail="Menu item not found")
    MENU_ITEMS[item_id]["price"] = f"{payload.price:.2f}"
    return MENU_ITEMS[item_id]


@app.post("/orders", status_code=201, response_model=OrderOut)
def create_order(payload: OrderCreateRequest):
    global NEXT_ORDER_ID
    subtotal = Decimal("0.00")
    resolved_items = []

    for req_item in payload.items:
        menu_item = MENU_ITEMS.get(req_item.menu_item_id)
        if not menu_item:
            raise HTTPException(status_code=404, detail=f"Menu item {req_item.menu_item_id} not found")
        if menu_item["stock"] < req_item.quantity:
            raise HTTPException(status_code=400, detail="Insufficient stock")
        unit_price = Decimal(menu_item["price"])
        subtotal += unit_price * req_item.quantity
        resolved_items.append({
            "menu_item_id": req_item.menu_item_id,
            "quantity": req_item.quantity,
            "unit_price": f"{unit_price:.2f}",
        })

    for req_item in payload.items:
        MENU_ITEMS[req_item.menu_item_id]["stock"] -= req_item.quantity

    discount = Decimal("0.00")
    final_amount = subtotal - discount

    order = {
        "id": NEXT_ORDER_ID,
        "items": resolved_items,
        "subtotal": f"{subtotal:.2f}",
        "discount": f"{discount:.2f}",
        "final_amount": f"{final_amount:.2f}",
        "status": "confirmed",
    }
    ORDERS[NEXT_ORDER_ID] = order
    NEXT_ORDER_ID += 1
    return order


@app.get("/orders/{order_id}", response_model=OrderOut)
def get_order(order_id: int):
    if order_id not in ORDERS:
        raise HTTPException(status_code=404, detail="Order not found")
    return ORDERS[order_id]


@app.post("/orders/{order_id}/cancel", response_model=OrderOut)
def cancel_order(order_id: int):
    if order_id not in ORDERS:
        raise HTTPException(status_code=404, detail="Order not found")
    order = ORDERS[order_id]
    order["status"] = "cancelled"
    return order


if os.getenv("APP_ENV") == "test":

    @app.post("/__test__/reset")
    def reset_test_state():
        _seed_data()
        return {"status": "reset"}
