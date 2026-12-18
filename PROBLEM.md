# Problem & Users — SMB-19 Production & Dispatch Planning Agent

> **Day 2 deliverable — Ziro.digital 20-Day Agent Internship**
> Status: draft for review. The SMB-19 agent is under development. This
> document defines the problem, users and scope; it does not claim that the
> planning features are implemented.

---

## 1. Purpose and context

SMB-19 is a proposed AI planning assistant for small and medium manufacturing
businesses (SMBs). It is intended to help an operations team prepare a **daily
production plan** and a matching **dispatch plan** from five inputs:

1. customer orders,
2. finished-goods (FG) inventory,
3. raw-material (RM) inventory,
4. the Bill of Materials (BOM) for each product, and
5. CNC and assembly machine capacity.

The agent is meant to assemble a draft plan, show the material and capacity
constraints behind it, and hand the draft to an authorised human for approval.
It must not release a production or dispatch plan on its own.

This document explains:

- who the target users are,
- how production and dispatch planning works today,
- what goes wrong in current manual workflows,
- the five user stories that define the first version,
- what is in and out of scope,
- the expected outcomes, and
- why human approval is mandatory before release.

It is the reference for the later data schema, agent design, tools, prompts,
evaluations and adoption work.

## 2. Target users

SMB-19 is designed for small and medium manufacturers whose daily production
and dispatch planning is handled by a small operations team rather than a
dedicated planning department. Organisation size and job titles vary by client;
the roles below describe the responsibilities the agent must support.

### 2.1 Primary users

| User | Main responsibility | What they need from SMB-19 |
|---|---|---|
| **Production planner / planning engineer** | Converts customer orders into a daily production plan and decides what to build first. | A consolidated view of orders, FG stock, RM stock, BOM requirements and machine capacity, with conflicts highlighted before scheduling. |
| **Dispatch coordinator** | Decides what is ready to ship, groups deliveries and coordinates release. | A dispatch plan that is prepared alongside production, with clear readiness and dependency information. |
| **Operations manager / plant manager** | Owns operational commitments and resolves exceptions. | A reviewable draft with explanations, so exceptions can be challenged or approved before release. |
| **Business owner / production head** | Accountable for customer commitments and operational risk, especially in smaller firms. | Confidence that no production or dispatch commitment is released without an authorised human decision. |

### 2.2 Supporting users

| User | Main responsibility | Interaction with SMB-19 |
|---|---|---|
| **Stores / inventory clerk** | Maintains FG and RM records and investigates stock discrepancies. | Provides stock data and confirms whether recorded quantities are usable. |
| **Machine shop / assembly supervisor** | Confirms machine availability, changeovers, maintenance and shop-floor constraints. | Provides capacity information and validates whether the proposed sequence is realistic. |
| **Order desk / sales coordinator** | Captures customer orders, due dates, quantities and priorities. | Provides order data and clarifies priority or delivery changes. |

### 2.3 User characteristics

The target users:

- work with spreadsheets, exported reports, paper notes and chat messages;
- are comfortable with everyday business software but are **not expected to
  write code or configure an AI model**;
- need short, plain-language explanations rather than a black-box answer;
- work under time pressure and deal with frequent interruptions and changes;
- remain accountable for customer commitments and shop-floor decisions;
- may have incomplete or inconsistent master data and need assumptions to be
  surfaced clearly.

### 2.4 Not the initial target users

- Large enterprises with a dedicated advanced planning and scheduling (APS)
  team or a fully integrated ERP planning suite.
- Customers and suppliers as direct operators of the agent. They may receive a
  released plan, but they do not run the planning workflow.
- A fully automated "lights-out" planning environment where no human reviews
  production or dispatch commitments.

## 3. Current production and dispatch planning workflow

The workflow below is the manual pattern this project targets. Not every
business performs every step in the same order, but the inputs and decisions are
representative of the problem SMB-19 is intended to address.

```
Customer orders
      +
Finished-goods stock
      +
Raw-material stock + BOM
      +
CNC and assembly capacity
      |
      v
Manual reconciliation (spreadsheets, notes, exports, chat)
      |
      v
Draft production plan  +  Draft dispatch plan
      |
      v
Informal review and release
```

### Step 1 — Collect the day's orders

The planner gathers customer orders from sales messages, order sheets, email or
an ERP export. Each order carries a product, quantity, due date and sometimes a
customer priority. Orders may arrive at different times and may change during
the day.

### Step 2 — Check finished-goods stock

The planner checks whether finished goods can cover any orders immediately. This
requires deciding which stock is already reserved, which stock is available, and
which orders still need production.

### Step 3 — Check raw materials against the BOM

For orders that need production, the planner multiplies the order quantity by
the BOM to calculate the required raw materials, then compares that requirement
with current RM stock. Missing or insufficient materials must be identified
before the order is promised.

### Step 4 — Check CNC and assembly capacity

The planner compares the remaining work with the available CNC and assembly
capacity, taking into account shifts, changeovers, maintenance and other jobs
already committed. Capacity is often checked informally or late in the process.

### Step 5 — Build the production plan

The planner sequences jobs, assigns them to machines or assembly stations, and
decides what can realistically be produced during the planning day. Priorities,
due dates, material availability and changeover effort all influence the
sequence.

### Step 6 — Build the dispatch plan

The planner identifies which orders will be ready, groups them into dispatch
runs, and coordinates with the dispatch team. In many manual setups this happens
after production planning rather than together with it.

### Step 7 — Communicate, revise and release

The plan is shared with the shop floor, stores and dispatch through a mix of
meetings, printed sheets, spreadsheets and chat messages. When an order, stock
level or machine breaks down, the planner revises the plan and communicates the
changes again.

## 4. Current problems

The following problems are the symptoms the agent is intended to address. They
describe the planning process, not the performance of any named business.

| Problem | What happens today | Why it matters |
|---|---|---|
| **Fragmented inputs** | Orders, FG stock, RM stock, BOM and capacity sit in separate files or systems. | The planner must reconcile them by hand before a plan can be trusted. |
| **Manual BOM calculation** | Material requirements are multiplied and totalled manually or in ad-hoc spreadsheets. | A missed component or a wrong quantity can invalidate the production plan. |
| **Late capacity check** | Machine availability is checked after orders have already been promised. | The plan may commit to work that cannot fit into the available CNC or assembly time. |
| **Production and dispatch separated** | Dispatch is planned after production, sometimes on the same morning. | Ready orders can be missed, and dispatch may not match what production can actually finish. |
| **Shortages discovered late** | Material gaps become visible only when the job reaches the shop floor. | The planner has to rework the schedule and may disappoint the customer. |
| **Manual replanning** | A change requires the planner to revisit several files and recalculate dependencies. | Revisions are slow, inconsistent and easy to forget to communicate. |
| **Rationale lives in people's heads** | The reason for a sequence or a delayed order is rarely written down. | Managers cannot review the decision, and the business cannot learn from past plans. |
| **Informal approval** | Plans are released through a chat message or verbal confirmation. | There is no clear record of who approved which version, or what changed afterwards. |
| **Data-quality issues** | Stock records may be stale, incomplete or duplicated. | The agent and the planner can reach different conclusions unless assumptions and conflicts are surfaced. |
| **Key-person dependency** | One planner often holds the full picture of orders, stock and machine constraints. | Absence, handover or a busy day can disrupt planning continuity. |

## 5. Limitations of existing manual workflows

The problems above are caused or amplified by structural limitations in manual
planning. These are limitations of the workflow, not a criticism of individual
planners.

| Limitation | Effect on the business |
|---|---|
| **No single planning record** | The order book, stock sheets, BOM files and capacity notes can drift apart. There is no authoritative draft that everyone reviews. |
| **Repeated manual calculations** | The same BOM and capacity calculations are redone for every change, increasing the chance of inconsistency. |
| **Limited what-if analysis** | Comparing alternatives — for example, a priority order versus a due-date order — requires rebuilding the spreadsheet by hand. |
| **Implicit constraints** | The reasons for a decision are not captured as data, so the plan cannot explain itself later. |
| **Hard-to-audit approvals** | A chat confirmation does not show the exact plan version that was approved or the assumptions behind it. |
| **Difficult handover** | A colleague cannot easily reconstruct why a job was scheduled or held. |
| **Inconsistent scaling** | As the order mix and product range grow, keeping the same manual process consistent becomes harder. |
| **Compounding errors** | A wrong stock figure or BOM quantity flows into the production plan and then into dispatch. |
| **Communication gaps** | The shop floor, stores and dispatch may work from different versions of the plan. |
| **No systematic learning** | Without a record of plans, exceptions and outcomes, the team cannot review recurring causes. |

## 6. User stories

The first version of SMB-19 must satisfy the following **five** user stories.
They define the minimum user-facing scope; they do not imply that the features
are already implemented.

1. **As a production planner, I want** the agent to combine the day's customer
   orders with finished-goods and raw-material stock, **so that** I can see
   which orders can be built without reconciling separate spreadsheets by hand.
2. **As a production planner, I want** the agent to check BOM requirements and
   CNC and assembly capacity before scheduling, **so that** I do not commit to
   production that cannot be completed.
3. **As a dispatch coordinator, I want** a dispatch plan that is prepared
   alongside the production plan, **so that** ready orders can be grouped and
   released without last-minute rework.
4. **As an operations manager, I want** each plan line to show the order, stock,
   material and capacity reason behind it, **so that** I can review exceptions
   and explain the plan to the team.
5. **As a business owner, I want** to review, edit, approve or reject the draft
   production and dispatch plan before release, **so that** no external
   commitment is made without human sign-off.

## 7. Scope

### 7.1 In scope for the first version

- A **daily planning cycle** that produces a draft production plan and a draft
  dispatch plan.
- Reading and reconciling the five defined inputs: customer orders, FG
  inventory, RM inventory, BOM and CNC/assembly capacity.
- Identifying material shortages and capacity conflicts **before** a plan is
  approved.
- Showing the reason behind each plan line, including the order, stock,
  material and capacity assumptions used.
- A human approval step before any plan is released.
- Synthetic data for development, tests and evaluation.
- An offline test mode so the workflow can be exercised without a paid model
  provider.
- A simple operator interface (terminal and/or API) for requesting a draft and
  recording an approval; the final channel will be confirmed in later design
  work.
- A record of the approved plan version and the approval decision, to be
  designed in a later day.

### 7.2 Out of scope for the first version

- Replacing the company's ERP, accounting or inventory system.
- Creating purchase orders or executing procurement.
- Machine control, PLC integration or IoT/real-time shop-floor data capture.
- Fully autonomous planning or release without human approval.
- Demand forecasting or long-range sales planning.
- Customer or supplier communication sent without human approval.
- HR, payroll or labour scheduling.
- Pricing, costing, invoicing or statutory compliance.
- Using real customer or production data in the repository; development data
  must be synthetic.
- Multi-plant optimisation or advanced multi-week scheduling.

### 7.3 Scope assumptions

- The business can provide the five inputs in a structured format, or export
  them in a format that can be converted to the Day 3 data schema.
- The planning horizon for the first version is the daily production and
  dispatch cycle.
- Planning priorities and rules will be confirmed with the project mentor or
  client; they are not assumed in this document.
- A human planner remains accountable for the final plan.
- SMB-19 is an assistant that prepares and explains a draft; it is not an
  autonomous planner.

### 7.4 Boundary with existing systems

SMB-19 is intended to sit **beside** existing business systems, not replace
them. It reads planning inputs, prepares a draft, and supports a human decision.
It does not write back to a live ERP, change inventory records or control
machines without a separate, explicitly approved integration.

## 8. Expected outcomes

These are target outcomes for the project, not measured results. No time, cost
or productivity savings are claimed at this stage.

1. **One consistent draft** — the planner works from a single draft production
   and dispatch plan derived from the five defined inputs.
2. **Constraints visible early** — material shortages and capacity conflicts
   are shown before the plan is approved, rather than discovered on the shop
   floor.
3. **Production and dispatch aligned** — the dispatch plan reflects what the
   production plan can actually make ready.
4. **Explainable decisions** — every plan line can be traced to its order,
   stock, material and capacity reason.
5. **Controlled release** — no production or dispatch plan leaves the business
   without an explicit human approval.
6. **Repeatable process** — the same inputs and rules produce a reviewable draft
   that can be compared with earlier versions.
7. **Testable behaviour** — planning scenarios can be exercised with synthetic
   data and scripted checks.

### 8.1 How success will be evaluated

Evaluation will use synthetic data and scripted scenarios. The project will
check:

| Area | What will be checked |
|---|---|
| **Input handling** | All five inputs are read and missing or inconsistent data is reported. |
| **Material planning** | BOM requirements are calculated and shortages are flagged. |
| **Capacity planning** | CNC and assembly limits are respected or the conflict is explained. |
| **Plan consistency** | Production and dispatch plans refer to the same orders and quantities. |
| **Explainability** | Each plan line shows the reason and assumptions behind it. |
| **Approval safety** | No release happens without an explicit approval; rejection stops release. |
| **Replanning** | A changed order, stock level or capacity constraint produces a new reviewable draft. |
| **Usability** | A planner can understand the draft and the exceptions without reading code. |

Real-world time or cost savings will only be claimed after a pilot with measured
data. This internship project uses synthetic scenarios, so it will report
functional and approval results rather than invented business savings.

## 9. Human approval requirement

### 9.1 Principle

**The agent prepares; the human decides; the system records the decision.**

SMB-19 may read data, calculate requirements, compare capacity and draft a plan.
It must not release a production or dispatch plan, or create an external
commitment, without an explicit approval from an authorised person.

### 9.2 Actions that require approval

At minimum, approval is required before:

- releasing or publishing the daily **production plan**;
- releasing or publishing the **dispatch plan**;
- sending a plan or dispatch commitment to customers, suppliers or other
  external parties;
- overriding a flagged material shortage or capacity conflict;
- making a material change to a plan that has already been approved.

### 9.3 Approval flow

1. The agent assembles a draft plan from the available inputs.
2. The agent presents the draft together with assumptions, exceptions and any
   unresolved conflicts.
3. An authorised human reviews the draft.
4. The human approves, edits or rejects it.
5. Only the approved version is released.
6. The system records the approver, time, plan version and decision (planned for
   a later day).
7. If the plan changes materially after approval, it must be reviewed and
   approved again.

### 9.4 Rules the agent must follow

- Never release a plan without explicit human approval.
- Never treat silence, a timeout or a lack of response as approval.
- Never hide, split or reword a plan to avoid the approval step.
- Never invent stock, BOM, capacity, order or customer data.
- Show unresolved conflicts instead of silently overriding them.
- Stop the release when approval is rejected.
- Require re-approval after a material change.
- Make the approval attributable to a named, authorised user.
- Never send external messages or commitments without approval.

### 9.5 Who approves

The approver will be an authorised production planner, operations manager or
business owner, as configured for the client. The exact role matrix and
escalation path will be confirmed during design. At least one named human with
authority over production and dispatch commitments must approve each release.

### 9.6 Current implementation status

The repository currently contains the generic Ziro agent scaffold, including a
`pending_action` state, an `approved` flag, a `NEEDS_APPROVAL` set and an
`/approve` API endpoint. These demonstrate the approval **pattern** with demo
tools only.

The SMB-19-specific release actions, approval screen, role checks and audit
record are **not implemented yet**. This section defines a requirement for later
days; it is not a claim of completed functionality.

## 10. Assumptions and open questions

### 10.1 Assumptions

- The target client is a small or medium manufacturer with a daily planning
  cycle.
- The five planning inputs can be made available in a structured or exportable
  form.
- The planner remains accountable for the final plan.
- Development and evaluation use synthetic data only.
- Human approval is mandatory for every plan release.
- The first version focuses on a single planning day and a single plant.

### 10.2 Open questions for the mentor / project coordinator

1. Which order sources and file formats must be supported first?
2. Which planning priorities should the agent use — due date, customer
   priority, changeover reduction, batch size, or a combination?
3. How is CNC and assembly capacity represented — machine-hours, shifts,
   calendars, maintenance windows, or a simpler daily limit?
4. Are partial builds and partial shipments allowed?
5. Who is authorised to approve a plan, and is there an escalation path?
6. Which audit fields are required for an approval record?
7. How should changes after release be handled and communicated?
8. Which existing systems, if any, need integration in the first version?
9. Is the required horizon only the current day, or also the next few days?
10. What planning rules must never be violated, even if the plan becomes less
    efficient?

These questions will be resolved as the specification is confirmed. They are
listed here so that later design work does not silently invent answers.

## 11. Glossary

| Term | Meaning in this project |
|---|---|
| **SMB** | Small or medium manufacturing business. |
| **Order** | A customer request for a product quantity by a due date, with an optional priority. |
| **FG** | Finished goods — products already manufactured and available to dispatch. |
| **RM** | Raw materials — inputs consumed during production. |
| **BOM** | Bill of Materials — the quantities of raw materials and components needed to make one unit of a product. |
| **CNC** | Computer numerical control machining equipment with limited available machine time. |
| **Assembly capacity** | The available time and resource limit for assembly operations. |
| **Production plan** | The proposed sequence of jobs, quantities and machine/assembly assignments for the planning day. |
| **Dispatch plan** | The proposed grouping and release of finished orders for delivery. |
| **Draft plan** | A plan prepared by the agent that has not been approved or released. |
| **Release** | Making a plan official or sharing it with the shop floor, dispatch team, customers or suppliers. |
| **Human approval** | An explicit, attributable decision by an authorised person to accept a draft plan before release. |

## 12. Document status and next steps

- **Day 2 status:** this problem definition is ready for review.
- **Code impact:** none. This document does not implement any planning feature.
- **Next step:** Day 3 will define the data schema for orders, FG stock, RM
  stock, BOM, machines, capacities and plans.
- **Then:** Day 4 synthetic data, Day 5 agent design, and later the tools,
  graph, API, evaluations and adoption kit.
- This document will be updated if the project specification or mentor feedback
  changes the problem, scope or approval rules.

---

*Prepared for the Ziro.digital SMB-19 internship review. No client names,
statistics, financial savings or performance results are claimed in this
document.*
