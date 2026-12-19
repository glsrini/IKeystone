#!/usr/bin/env python3
"""
Bank vault access management.

Two classes do the work:

  VaultAccessControl     - decides WHO may do WHAT: employee records, roles and
                           their permitted activities, PIN authentication,
                           lockout after failed attempts, sessions, vault
                           hours, withdrawal limits, and the audit log.

  BankVaultAccessManager - the vault itself: opening/closing, cash deposits
                           and withdrawals, safe-deposit boxes, inventory,
                           and emergency lockdown. Every operation is checked
                           by VaultAccessControl before it runs.

Run this file directly to see a demonstration.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from enum import Enum, auto
from typing import Callable, Optional


# --------------------------------------------------------------------------
# Roles, activities and policy
# --------------------------------------------------------------------------

class Role(Enum):
    TELLER = "Teller"
    VAULT_CUSTODIAN = "Vault Custodian"
    BRANCH_MANAGER = "Branch Manager"
    AUDITOR = "Auditor"
    SECURITY_OFFICER = "Security Officer"


class Activity(Enum):
    OPEN_VAULT = auto()
    CLOSE_VAULT = auto()
    DEPOSIT_CASH = auto()
    WITHDRAW_CASH = auto()
    ACCESS_SAFE_DEPOSIT_BOX = auto()
    VIEW_INVENTORY = auto()
    VIEW_AUDIT_LOG = auto()
    MANAGE_EMPLOYEES = auto()
    EMERGENCY_LOCKDOWN = auto()
    LIFT_LOCKDOWN = auto()


# Which activities each role is allowed to perform.
ROLE_PERMISSIONS: dict[Role, frozenset[Activity]] = {
    Role.TELLER: frozenset({
        Activity.DEPOSIT_CASH,
        Activity.WITHDRAW_CASH,
        Activity.VIEW_INVENTORY,
    }),
    Role.VAULT_CUSTODIAN: frozenset({
        Activity.OPEN_VAULT,
        Activity.CLOSE_VAULT,
        Activity.DEPOSIT_CASH,
        Activity.WITHDRAW_CASH,
        Activity.ACCESS_SAFE_DEPOSIT_BOX,
        Activity.VIEW_INVENTORY,
    }),
    Role.BRANCH_MANAGER: frozenset(Activity),          # every activity
    Role.AUDITOR: frozenset({
        Activity.VIEW_INVENTORY,
        Activity.VIEW_AUDIT_LOG,
    }),
    Role.SECURITY_OFFICER: frozenset({
        Activity.CLOSE_VAULT,
        Activity.EMERGENCY_LOCKDOWN,
        Activity.VIEW_AUDIT_LOG,
    }),
}

# Maximum single cash withdrawal per role (None = no limit).
WITHDRAWAL_LIMITS: dict[Role, Optional[Decimal]] = {
    Role.TELLER: Decimal("10000.00"),
    Role.VAULT_CUSTODIAN: Decimal("100000.00"),
    Role.BRANCH_MANAGER: None,
}

# Physical vault activities are only allowed during vault hours.
HOURS_RESTRICTED: frozenset[Activity] = frozenset({
    Activity.OPEN_VAULT,
    Activity.DEPOSIT_CASH,
    Activity.WITHDRAW_CASH,
    Activity.ACCESS_SAFE_DEPOSIT_BOX,
})
VAULT_OPEN_TIME = time(8, 0)
VAULT_CLOSE_TIME = time(18, 0)
VAULT_WEEKDAYS = range(0, 5)          # Monday (0) .. Friday (4)

# Activities still allowed while the vault is in emergency lockdown.
ALLOWED_DURING_LOCKDOWN: frozenset[Activity] = frozenset({
    Activity.LIFT_LOCKDOWN,
    Activity.VIEW_AUDIT_LOG,
    Activity.VIEW_INVENTORY,
})


# --------------------------------------------------------------------------
# Exceptions and records
# --------------------------------------------------------------------------

class VaultError(Exception):
    """Base class for vault errors."""


class AuthenticationError(VaultError):
    """Bad credentials, locked account, or invalid/expired session."""


class AccessDeniedError(VaultError):
    """The employee is authenticated but not allowed to do this."""


class VaultStateError(VaultError):
    """The vault is not in a state that allows this operation."""


@dataclass
class Employee:
    employee_id: str
    name: str
    role: Role
    pin_salt: bytes
    pin_hash: bytes
    active: bool = True
    failed_attempts: int = 0
    locked: bool = False

    def __str__(self) -> str:
        return f"{self.name} ({self.employee_id}, {self.role.value})"


@dataclass(frozen=True)
class AuditEntry:
    timestamp: datetime
    employee_id: str
    action: str
    allowed: bool
    detail: str = ""

    def __str__(self) -> str:
        status = "OK    " if self.allowed else "DENIED"
        line = (f"{self.timestamp:%Y-%m-%d %H:%M:%S}  {status}  "
                f"{self.employee_id:<8} {self.action}")
        return f"{line} - {self.detail}" if self.detail else line


@dataclass
class _Session:
    employee_id: str
    expires_at: datetime


# --------------------------------------------------------------------------
# VaultAccessControl
# --------------------------------------------------------------------------

class VaultAccessControl:
    """Authentication, authorization and auditing for vault activities."""

    PBKDF2_ITERATIONS = 200_000
    MIN_PIN_LENGTH = 6

    def __init__(
        self,
        clock: Callable[[], datetime] = datetime.now,
        max_failed_attempts: int = 3,
        session_ttl: timedelta = timedelta(minutes=15),
    ) -> None:
        self._clock = clock
        self._max_failed_attempts = max_failed_attempts
        self._session_ttl = session_ttl
        self._employees: dict[str, Employee] = {}
        self._sessions: dict[str, _Session] = {}
        self._audit_log: list[AuditEntry] = []

    # ---- employee records -------------------------------------------------

    def register_employee(self, employee_id: str, name: str,
                          role: Role, pin: str) -> Employee:
        if employee_id in self._employees:
            raise ValueError(f"Employee {employee_id} already exists")
        self._validate_pin(pin)
        salt = secrets.token_bytes(16)
        employee = Employee(employee_id, name, role, salt,
                            self._hash_pin(pin, salt))
        self._employees[employee_id] = employee
        self.record("SYSTEM", "REGISTER_EMPLOYEE", True,
                    f"{employee_id} as {role.value}")
        return employee

    def deactivate_employee(self, employee_id: str) -> None:
        employee = self._get_employee(employee_id)
        employee.active = False
        self._end_sessions_for(employee_id)

    def unlock_employee(self, employee_id: str) -> None:
        employee = self._get_employee(employee_id)
        employee.locked = False
        employee.failed_attempts = 0

    def get_employee(self, employee_id: str) -> Employee:
        return self._get_employee(employee_id)

    # ---- authentication ---------------------------------------------------

    def authenticate(self, employee_id: str, pin: str) -> str:
        """Check the PIN and return a session token."""
        employee = self._employees.get(employee_id)

        if employee is None:
            self.record(employee_id, "LOGIN", False, "unknown employee")
            raise AuthenticationError("Invalid employee ID or PIN")
        if not employee.active:
            self.record(employee_id, "LOGIN", False, "employee deactivated")
            raise AuthenticationError("Account is deactivated")
        if employee.locked:
            self.record(employee_id, "LOGIN", False, "account locked")
            raise AuthenticationError("Account is locked; contact a manager")

        if not hmac.compare_digest(self._hash_pin(pin, employee.pin_salt),
                                   employee.pin_hash):
            employee.failed_attempts += 1
            if employee.failed_attempts >= self._max_failed_attempts:
                employee.locked = True
                self.record(employee_id, "LOGIN", False,
                            f"wrong PIN; account locked after "
                            f"{employee.failed_attempts} attempts")
            else:
                self.record(employee_id, "LOGIN", False,
                            f"wrong PIN (attempt {employee.failed_attempts})")
            raise AuthenticationError("Invalid employee ID or PIN")

        employee.failed_attempts = 0
        token = secrets.token_urlsafe(32)
        self._sessions[token] = _Session(employee_id,
                                         self._clock() + self._session_ttl)
        self.record(employee_id, "LOGIN", True)
        return token

    def logout(self, token: str) -> None:
        session = self._sessions.pop(token, None)
        if session:
            self.record(session.employee_id, "LOGOUT", True)

    # ---- authorization ----------------------------------------------------

    def authorize(self, token: str, activity: Activity,
                  detail: str = "", vault_locked_down: bool = False) -> Employee:
        """Return the employee if they may perform `activity` now, else raise."""
        employee = self._employee_for_session(token)

        def deny(reason: str) -> None:
            text = f"{reason}; {detail}" if detail else reason
            self.record(employee.employee_id, activity.name, False, text)
            raise AccessDeniedError(f"{employee.name}: {reason}")

        if activity not in ROLE_PERMISSIONS.get(employee.role, frozenset()):
            deny(f"role {employee.role.value} may not perform {activity.name}")

        if vault_locked_down and activity not in ALLOWED_DURING_LOCKDOWN:
            deny("vault is in emergency lockdown")

        if activity in HOURS_RESTRICTED and not self.within_vault_hours():
            deny("outside vault hours")

        return employee

    def within_vault_hours(self) -> bool:
        now = self._clock()
        return (now.weekday() in VAULT_WEEKDAYS
                and VAULT_OPEN_TIME <= now.time() < VAULT_CLOSE_TIME)

    @staticmethod
    def withdrawal_limit(role: Role) -> Optional[Decimal]:
        return WITHDRAWAL_LIMITS.get(role)

    # ---- audit log --------------------------------------------------------

    def record(self, employee_id: str, action: str,
               allowed: bool, detail: str = "") -> None:
        self._audit_log.append(
            AuditEntry(self._clock(), employee_id, action, allowed, detail))

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Read-only copy of the log."""
        return tuple(self._audit_log)

    # ---- helpers ----------------------------------------------------------

    def _employee_for_session(self, token: str) -> Employee:
        session = self._sessions.get(token)
        if session is None:
            raise AuthenticationError("Invalid session; please log in")
        if self._clock() >= session.expires_at:
            del self._sessions[token]
            self.record(session.employee_id, "SESSION", False, "session expired")
            raise AuthenticationError("Session expired; please log in again")
        employee = self._employees[session.employee_id]
        if not employee.active or employee.locked:
            del self._sessions[token]
            raise AuthenticationError("Account is no longer allowed access")
        return employee

    def _get_employee(self, employee_id: str) -> Employee:
        try:
            return self._employees[employee_id]
        except KeyError:
            raise ValueError(f"No employee {employee_id}") from None

    def _end_sessions_for(self, employee_id: str) -> None:
        for token in [t for t, s in self._sessions.items()
                      if s.employee_id == employee_id]:
            del self._sessions[token]

    def _validate_pin(self, pin: str) -> None:
        if not (pin.isdigit() and len(pin) >= self.MIN_PIN_LENGTH):
            raise ValueError(
                f"PIN must be at least {self.MIN_PIN_LENGTH} digits")

    def _hash_pin(self, pin: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac("sha256", pin.encode(), salt,
                                   self.PBKDF2_ITERATIONS)


# --------------------------------------------------------------------------
# BankVaultAccessManager
# --------------------------------------------------------------------------

class BankVaultAccessManager:
    """The vault and the operations employees perform on it."""

    def __init__(self, access_control: VaultAccessControl,
                 initial_cash: Decimal = Decimal("0.00")) -> None:
        self._ac = access_control
        self._cash = Decimal(initial_cash).quantize(Decimal("0.01"))
        self._is_open = False
        self._locked_down = False
        self._lockdown_reason = ""
        self._boxes: dict[str, str] = {}      # box id -> customer id

    # ---- vault open / close (dual control) --------------------------------

    def open_vault(self, token_1: str, token_2: str) -> None:
        """Opening needs two different authorized employees (dual control)."""
        first = self._authorize(token_1, Activity.OPEN_VAULT)
        second = self._authorize(token_2, Activity.OPEN_VAULT)
        if first.employee_id == second.employee_id:
            self._ac.record(first.employee_id, Activity.OPEN_VAULT.name, False,
                            "dual control needs two different employees")
            raise AccessDeniedError("Dual control: two different employees "
                                    "must open the vault")
        if self._is_open:
            raise VaultStateError("Vault is already open")
        self._is_open = True
        self._ac.record(first.employee_id, Activity.OPEN_VAULT.name, True,
                        f"with {second.employee_id}")

    def close_vault(self, token: str) -> None:
        employee = self._authorize(token, Activity.CLOSE_VAULT)
        if not self._is_open:
            raise VaultStateError("Vault is already closed")
        self._is_open = False
        self._ac.record(employee.employee_id, Activity.CLOSE_VAULT.name, True)

    # ---- cash -------------------------------------------------------------

    def deposit_cash(self, token: str, amount) -> Decimal:
        value = self._parse_amount(amount)
        employee = self._authorize(token, Activity.DEPOSIT_CASH, f"${value:,}")
        self._require_open(employee, Activity.DEPOSIT_CASH)
        self._cash += value
        self._ac.record(employee.employee_id, Activity.DEPOSIT_CASH.name, True,
                        f"${value:,}; balance ${self._cash:,}")
        return self._cash

    def withdraw_cash(self, token: str, amount) -> Decimal:
        value = self._parse_amount(amount)
        employee = self._authorize(token, Activity.WITHDRAW_CASH, f"${value:,}")
        self._require_open(employee, Activity.WITHDRAW_CASH)

        limit = self._ac.withdrawal_limit(employee.role)
        if limit is not None and value > limit:
            self._ac.record(employee.employee_id, Activity.WITHDRAW_CASH.name,
                            False, f"${value:,} exceeds limit ${limit:,}")
            raise AccessDeniedError(
                f"{employee.name}: ${value:,} exceeds your limit of ${limit:,}")
        if value > self._cash:
            self._ac.record(employee.employee_id, Activity.WITHDRAW_CASH.name,
                            False, f"${value:,} exceeds vault balance")
            raise VaultStateError("Insufficient cash in vault")

        self._cash -= value
        self._ac.record(employee.employee_id, Activity.WITHDRAW_CASH.name, True,
                        f"${value:,}; balance ${self._cash:,}")
        return self._cash

    # ---- safe-deposit boxes -----------------------------------------------

    def assign_safe_deposit_box(self, token: str, box_id: str,
                                customer_id: str) -> None:
        employee = self._authorize(token, Activity.MANAGE_EMPLOYEES,
                                   f"assign box {box_id}")
        if box_id in self._boxes:
            raise VaultStateError(f"Box {box_id} is already assigned")
        self._boxes[box_id] = customer_id
        self._ac.record(employee.employee_id, "ASSIGN_BOX", True,
                        f"box {box_id} -> customer {customer_id}")

    def access_safe_deposit_box(self, token: str, box_id: str,
                                customer_id: str) -> None:
        """Escort a customer to their box; the customer must own it."""
        employee = self._authorize(token, Activity.ACCESS_SAFE_DEPOSIT_BOX,
                                   f"box {box_id}")
        self._require_open(employee, Activity.ACCESS_SAFE_DEPOSIT_BOX)
        owner = self._boxes.get(box_id)
        if owner is None or owner != customer_id:
            self._ac.record(employee.employee_id,
                            Activity.ACCESS_SAFE_DEPOSIT_BOX.name, False,
                            f"box {box_id}: customer {customer_id} is not owner")
            raise AccessDeniedError(f"Customer {customer_id} does not own "
                                    f"box {box_id}")
        self._ac.record(employee.employee_id,
                        Activity.ACCESS_SAFE_DEPOSIT_BOX.name, True,
                        f"box {box_id} for customer {customer_id}")

    # ---- reporting --------------------------------------------------------

    def view_inventory(self, token: str) -> dict:
        employee = self._authorize(token, Activity.VIEW_INVENTORY)
        self._ac.record(employee.employee_id, Activity.VIEW_INVENTORY.name, True)
        return {
            "vault_open": self._is_open,
            "locked_down": self._locked_down,
            "cash": self._cash,
            "safe_deposit_boxes_assigned": len(self._boxes),
        }

    def view_audit_log(self, token: str) -> tuple[AuditEntry, ...]:
        employee = self._authorize(token, Activity.VIEW_AUDIT_LOG)
        self._ac.record(employee.employee_id, Activity.VIEW_AUDIT_LOG.name, True)
        return self._ac.audit_log

    # ---- emergency lockdown -----------------------------------------------

    def emergency_lockdown(self, token: str, reason: str) -> None:
        employee = self._authorize(token, Activity.EMERGENCY_LOCKDOWN, reason)
        self._locked_down = True
        self._lockdown_reason = reason
        self._is_open = False
        self._ac.record(employee.employee_id,
                        Activity.EMERGENCY_LOCKDOWN.name, True, reason)

    def lift_lockdown(self, token: str) -> None:
        employee = self._authorize(token, Activity.LIFT_LOCKDOWN)
        if not self._locked_down:
            raise VaultStateError("Vault is not in lockdown")
        self._locked_down = False
        self._ac.record(employee.employee_id, Activity.LIFT_LOCKDOWN.name, True,
                        f"was: {self._lockdown_reason}")
        self._lockdown_reason = ""

    # ---- employee administration ------------------------------------------

    def add_employee(self, token: str, employee_id: str, name: str,
                     role: Role, pin: str) -> Employee:
        admin = self._authorize(token, Activity.MANAGE_EMPLOYEES,
                                f"add {employee_id}")
        new_employee = self._ac.register_employee(employee_id, name, role, pin)
        self._ac.record(admin.employee_id, Activity.MANAGE_EMPLOYEES.name, True,
                        f"added {employee_id} as {role.value}")
        return new_employee

    def deactivate_employee(self, token: str, employee_id: str) -> None:
        admin = self._authorize(token, Activity.MANAGE_EMPLOYEES,
                                f"deactivate {employee_id}")
        self._ac.deactivate_employee(employee_id)
        self._ac.record(admin.employee_id, Activity.MANAGE_EMPLOYEES.name, True,
                        f"deactivated {employee_id}")

    def unlock_employee(self, token: str, employee_id: str) -> None:
        admin = self._authorize(token, Activity.MANAGE_EMPLOYEES,
                                f"unlock {employee_id}")
        self._ac.unlock_employee(employee_id)
        self._ac.record(admin.employee_id, Activity.MANAGE_EMPLOYEES.name, True,
                        f"unlocked {employee_id}")

    # ---- helpers ----------------------------------------------------------

    def _authorize(self, token: str, activity: Activity,
                   detail: str = "") -> Employee:
        return self._ac.authorize(token, activity, detail,
                                  vault_locked_down=self._locked_down)

    def _require_open(self, employee: Employee, activity: Activity) -> None:
        if not self._is_open:
            self._ac.record(employee.employee_id, activity.name, False,
                            "vault is closed")
            raise VaultStateError("Vault is closed")

    @staticmethod
    def _parse_amount(amount) -> Decimal:
        try:
            value = Decimal(str(amount)).quantize(Decimal("0.01"))
        except InvalidOperation:
            raise ValueError(f"Invalid amount: {amount!r}") from None
        if value <= 0:
            raise ValueError("Amount must be positive")
        return value


# --------------------------------------------------------------------------
# Demonstration
# --------------------------------------------------------------------------

def _demo() -> None:
    # A controllable clock so the demo does not depend on the real time.
    current = {"now": datetime(2026, 12, 16, 10, 0)}       # a Wednesday, 10:00
    clock = lambda: current["now"]                          # noqa: E731

    ac = VaultAccessControl(clock=clock)
    vault = BankVaultAccessManager(ac, initial_cash=Decimal("250000.00"))

    # Bootstrap the first manager directly; everyone else is added by them.
    ac.register_employee("M001", "Priya Shah", Role.BRANCH_MANAGER, "482913")
    mgr = ac.authenticate("M001", "482913")

    vault.add_employee(mgr, "C001", "Leo Martin", Role.VAULT_CUSTODIAN, "771204")
    vault.add_employee(mgr, "T001", "Ana Lopez", Role.TELLER, "305518")
    vault.add_employee(mgr, "A001", "Sam Okafor", Role.AUDITOR, "660142")
    vault.add_employee(mgr, "S001", "Kim Novak", Role.SECURITY_OFFICER, "918273")
    vault.assign_safe_deposit_box(mgr, "B-101", "CUST-42")

    cust = ac.authenticate("C001", "771204")
    teller = ac.authenticate("T001", "305518")
    auditor = ac.authenticate("A001", "660142")
    security = ac.authenticate("S001", "918273")

    def attempt(label: str, action: Callable[[], object]) -> None:
        try:
            result = action()
            print(f"  [OK]      {label}" + (f" -> {result}" if result is not None else ""))
        except VaultError as exc:
            print(f"  [BLOCKED] {label}: {exc}")

    print("\n== Opening the vault ==")
    attempt("Teller opens vault with manager", lambda: vault.open_vault(teller, mgr))
    attempt("Custodian opens vault alone (same person twice)",
            lambda: vault.open_vault(cust, cust))
    attempt("Custodian + manager open vault", lambda: vault.open_vault(cust, mgr))

    print("\n== Cash ==")
    attempt("Teller deposits $5,000", lambda: vault.deposit_cash(teller, "5000"))
    attempt("Teller withdraws $8,000", lambda: vault.withdraw_cash(teller, 8000))
    attempt("Teller withdraws $25,000 (over limit)",
            lambda: vault.withdraw_cash(teller, 25000))
    attempt("Custodian withdraws $25,000", lambda: vault.withdraw_cash(cust, 25000))
    attempt("Auditor withdraws $100", lambda: vault.withdraw_cash(auditor, 100))

    print("\n== Safe-deposit boxes ==")
    attempt("Custodian opens B-101 for its owner",
            lambda: vault.access_safe_deposit_box(cust, "B-101", "CUST-42"))
    attempt("Custodian opens B-101 for someone else",
            lambda: vault.access_safe_deposit_box(cust, "B-101", "CUST-99"))
    attempt("Teller opens B-101",
            lambda: vault.access_safe_deposit_box(teller, "B-101", "CUST-42"))

    print("\n== Failed logins ==")
    for i in range(3):
        attempt(f"Teller T001 wrong PIN #{i + 1}",
                lambda: ac.authenticate("T001", "000000"))
    attempt("Teller T001 correct PIN after lockout",
            lambda: ac.authenticate("T001", "305518") and "logged in")
    attempt("Manager unlocks T001", lambda: vault.unlock_employee(mgr, "T001"))

    print("\n== Emergency lockdown ==")
    attempt("Security officer triggers lockdown",
            lambda: vault.emergency_lockdown(security, "alarm in zone 3"))
    attempt("Custodian deposits during lockdown",
            lambda: vault.deposit_cash(cust, 100))
    attempt("Security officer lifts lockdown", lambda: vault.lift_lockdown(security))
    attempt("Manager lifts lockdown", lambda: vault.lift_lockdown(mgr))

    print("\n== After hours ==")
    current["now"] = datetime(2026, 12, 16, 18, 55)
    mgr = ac.authenticate("M001", "482913")      # fresh sessions
    cust = ac.authenticate("C001", "771204")
    current["now"] = datetime(2026, 12, 16, 19, 0)
    attempt("Custodian + manager open vault at 19:00",
            lambda: vault.open_vault(cust, mgr))
    current["now"] = datetime(2026, 12, 16, 19, 30)
    attempt("Custodian acts on a 35-minute-old session",
            lambda: vault.view_inventory(cust))

    current["now"] = datetime(2026, 12, 16, 19, 35)
    security = ac.authenticate("S001", "918273")
    auditor = ac.authenticate("A001", "660142")
    teller = ac.authenticate("T001", "305518")

    print("\n== Reports ==")
    attempt("Auditor views inventory", lambda: vault.view_inventory(auditor))
    attempt("Teller views audit log", lambda: vault.view_audit_log(teller))

    print("\n== Audit log (viewed by security officer) ==")
    for entry in vault.view_audit_log(security):
        print(" ", entry)


if __name__ == "__main__":
    _demo()
