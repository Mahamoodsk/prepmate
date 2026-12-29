"""Generate validated role question banks for SDE, AI Engineer, and ML Engineer.

Keeps Data Scientist (`questions_ds_v2.jsonl`, 56 questions) untouched so Stage 1
frozen splits and benchmark artifacts remain completely reproducible, while adding
original, conceptual, spoken-interview-ready question banks for the remaining
three roles defined in the PrepMate specification:
- Software Development Engineer (`questions_sde_v1.jsonl`, 27 questions across 9 topics)
- AI Engineer (`questions_ai_v1.jsonl`, 33 questions across 11 topics)
- Machine Learning Engineer (`questions_mle_v1.jsonl`, 30 questions across 10 topics)

Usage:
    PYTHONPATH=src python scripts/build_role_question_banks.py
"""
# ruff: noqa: E501

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ml_eval.schemas import ExpectedConcept, Question  # noqa: E402


def _q(
    question_id: str,
    role: str,
    topic: str,
    difficulty: str,
    question_text: str,
    reference_answer: str,
    concepts: list[tuple[str, float, bool]],
) -> Question:
    return Question(
        question_id=question_id,
        role=role,  # type: ignore[arg-type]
        topic=topic,
        difficulty=difficulty,  # type: ignore[arg-type]
        question_text=question_text,
        reference_answer=reference_answer,
        expected_concepts=[
            ExpectedConcept(id=f"c{idx}", text=text, weight=weight, is_critical=crit)
            for idx, (text, weight, crit) in enumerate(concepts, start=1)
        ],
        source="original",
        source_url=None,
    )


def build_sde_questions() -> list[Question]:
    r = "sde"
    return [
        # 1. programming_languages
        _q(
            "sde_lang_001",
            r,
            "programming_languages",
            "easy",
            "How do statically typed compiled languages like Java or C++ compare with dynamically typed languages like Python in terms of error detection and runtime performance?",
            "Statically typed languages check variable types at compile time, catching type mismatches early and enabling ahead-of-time compiler optimizations that run faster. Dynamically typed languages like Python check types at runtime, trading execution speed for faster prototyping and concise syntax.",
            [
                ("Static typing catches type errors at compile time before execution", 1.5, True),
                ("Compiled languages usually achieve higher runtime performance through ahead-of-time optimization", 1.5, True),
                ("Dynamic typing validates types at runtime and often speeds up initial development", 1.25, False),
            ],
        ),
        _q(
            "sde_lang_002",
            r,
            "programming_languages",
            "medium",
            "What is the difference between stack memory and heap memory, and how do garbage collection and RAII manage heap allocations?",
            "The stack stores local variables and call frames in contiguous LIFO order and is freed automatically when functions return. The heap stores dynamically sized or long-lived objects across scopes; garbage collection reclaims unreachable heap objects automatically at runtime, whereas RAII in C++ ties heap ownership to object lifetimes so destructors release memory deterministically.",
            [
                ("Stack memory stores call frames and local variables in fast LIFO order freed on return", 1.5, True),
                ("Heap memory supports dynamic allocation and objects that outlive a single function scope", 1.5, True),
                ("Garbage collection automatically reclaims unreachable heap objects at runtime", 1.0, False),
                ("RAII releases resources deterministically when an owning object leaves scope", 1.0, False),
            ],
        ),
        _q(
            "sde_lang_003",
            r,
            "programming_languages",
            "hard",
            "How do multithreading and asynchronous event loops differ for I/O-bound versus CPU-bound workloads, and what synchronization risks do shared-memory threads introduce?",
            "Asynchronous event loops handle thousands of concurrent I/O-bound operations on one thread without context-switch overhead, whereas CPU-bound tasks block an event loop and require multi-core parallelism or separate processes in Python due to the GIL. Shared-memory threads run concurrently across cores but risk race conditions and deadlocks without proper synchronization primitives like locks.",
            [
                ("Async event loops excel at I/O-bound concurrency without per-task thread overhead", 1.5, True),
                ("CPU-bound work blocks an event loop and benefits from true multi-core threads or processes", 1.5, True),
                ("Shared-memory threads risk race conditions and deadlocks without careful synchronization", 1.5, True),
            ],
        ),
        # 2. data_structures_algorithms
        _q(
            "sde_dsa_001",
            r,
            "data_structures_algorithms",
            "easy",
            "Compare arrays and linked lists in terms of memory layout, random access time complexity, and insertion or deletion costs.",
            "Arrays store elements in contiguous memory, enabling O(1) random access by index and strong cache locality, though inserting or deleting in the middle costs O(n) due to shifting elements. Linked lists store nodes non-contiguously with pointers, supporting O(1) insertion or deletion at a known node at the cost of O(n) sequential lookup and extra pointer memory.",
            [
                ("Arrays use contiguous memory and provide O(1) random access by index", 1.5, True),
                ("Middle insertions or deletions in an array take O(n) time due to shifting elements", 1.25, True),
                ("Linked lists allow O(1) insertion or deletion given a node reference using pointers", 1.25, True),
                ("Linked lists require O(n) traversal for random access and extra pointer overhead", 1.0, False),
            ],
        ),
        _q(
            "sde_dsa_002",
            r,
            "data_structures_algorithms",
            "medium",
            "How does a hash table achieve O(1) average lookup time, how are collisions handled, and when can performance degrade to O(n)?",
            "A hash table maps keys through a hash function into array bucket indices, giving O(1) expected lookup when keys distribute uniformly and load factor stays bounded. Collisions occur when distinct keys map to the same bucket and are resolved via separate chaining or open addressing; poorly distributed hashes or unresized full tables can pile keys into one bucket and degrade lookup to O(n).",
            [
                ("A hash function maps keys to bucket indices for O(1) average-case lookup", 1.5, True),
                ("Collisions occur when multiple keys hash to the same index and are handled via chaining or open addressing", 1.5, True),
                ("Poor hash distribution or excessive load factor degrades lookup complexity toward O(n)", 1.5, True),
            ],
        ),
        _q(
            "sde_dsa_003",
            r,
            "data_structures_algorithms",
            "hard",
            "Compare Breadth-First Search and Depth-First Search in memory usage, data structures, and when BFS finds shortest paths while Dijkstra is required instead.",
            "BFS uses a queue to explore graphs level by level and guarantees the shortest path in unweighted graphs, though its memory grows with the graph's width. DFS uses a stack or recursion to follow branches deeply, using memory proportional to path depth, and neither unweighted traversal guarantees optimal paths when edges have non-uniform positive weights where Dijkstra's priority-queue approach is needed.",
            [
                ("BFS uses a queue for level-order traversal and finds shortest paths in unweighted graphs", 1.5, True),
                ("DFS uses a stack or recursion and consumes memory proportional to traversal depth", 1.25, True),
                ("Weighted graphs with positive unequal edge costs require Dijkstra instead of plain BFS", 1.5, True),
            ],
        ),
        # 3. oop
        _q(
            "sde_oop_001",
            r,
            "oop",
            "easy",
            "Explain the difference between encapsulation and abstraction in Object-Oriented Programming with an example.",
            "Encapsulation bundles data and methods inside a class and restricts direct external access to internal state using visibility modifiers like private fields. Abstraction hides low-level implementation details behind a simplified public interface or abstract contract; for example, a payment service exposes a simple pay method while encapsulating card-token validation and hiding gateway retry internals.",
            [
                ("Encapsulation bundles state with behavior and restricts direct external access to internal fields", 1.5, True),
                ("Abstraction exposes an essential interface while hiding underlying implementation complexity", 1.5, True),
                ("A concrete example distinguishes hiding internal state from simplifying external usage", 1.0, False),
            ],
        ),
        _q(
            "sde_oop_002",
            r,
            "oop",
            "medium",
            "Why is composition often preferred over inheritance in software design, and how does runtime polymorphism support extensible code?",
            "Composition builds classes from interchangeable collaborator objects rather than locking into rigid parent-child hierarchies, avoiding fragile base-class coupling and enabling runtime behavior swaps. Runtime polymorphism lets callers depend on a shared interface or base type while dynamic dispatch invokes each concrete implementation without modifying calling code.",
            [
                ("Composition avoids tight coupling to fragile parent classes and supports flexible behavior reuse", 1.5, True),
                ("Inheritance creates rigid compile-time hierarchies that break easily when base classes change", 1.25, True),
                ("Runtime polymorphism dispatches method calls dynamically to concrete subtypes through a shared interface", 1.5, True),
            ],
        ),
        _q(
            "sde_oop_003",
            r,
            "oop",
            "hard",
            "Explain the Liskov Substitution Principle and Dependency Inversion Principle in SOLID design, and describe what breaks when either is violated.",
            "The Liskov Substitution Principle states that any subtype must be usable wherever its base type is expected without breaking invariants or throwing unexpected errors—for example, overriding a mutable Rectangle setter in Square so width changes silently alter height. Dependency Inversion states that high-level business logic should depend on abstractions rather than concrete database or client classes, otherwise unit testing and swapping providers become tightly coupled.",
            [
                ("Liskov Substitution requires subtypes to honor the behavioral contract and invariants of the base type", 1.5, True),
                ("Dependency Inversion decouples high-level modules from low-level details by depending on abstractions", 1.5, True),
                ("Violating LSP breaks caller assumptions while violating DIP couples core logic to concrete implementations", 1.25, True),
            ],
        ),
        # 4. dbms
        _q(
            "sde_dbms_001",
            r,
            "dbms",
            "easy",
            "What do the four ACID properties stand for in relational databases, and why does each matter for reliable transactions?",
            "Atomicity ensures a transaction runs all-or-nothing so partial failures roll back completely. Consistency guarantees every committed transaction leaves the database satisfying schema constraints and invariants. Isolation prevents concurrent transactions from corrupting each other's intermediate state, and Durability guarantees committed changes survive crashes via write-ahead logs or persistent storage.",
            [
                ("Atomicity executes transactions as an indivisible all-or-nothing unit", 1.5, True),
                ("Consistency enforces valid database invariants and constraints before and after transactions", 1.25, True),
                ("Isolation keeps concurrent transactions from observing broken intermediate states", 1.25, True),
                ("Durability ensures committed data survives crashes in persistent storage", 1.25, True),
            ],
        ),
        _q(
            "sde_dbms_002",
            r,
            "dbms",
            "medium",
            "Compare database normalization up to Third Normal Form with controlled denormalization regarding data integrity and query performance.",
            "Normalization up to 3NF removes redundant columns and ensures non-key attributes depend strictly on the key, eliminating update, insert, and delete anomalies. Controlled denormalization intentionally duplicates selected fields to avoid expensive multi-table joins on read-heavy paths, at the cost of extra storage and application or trigger logic to keep copies synchronized.",
            [
                ("Normalization eliminates duplicate data and prevents insert, update, and delete anomalies", 1.5, True),
                ("Denormalization duplicates data deliberately to speed up read queries by reducing joins", 1.5, True),
                ("Denormalization increases write complexity and risk of inconsistent copies", 1.25, True),
            ],
        ),
        _q(
            "sde_dbms_003",
            r,
            "dbms",
            "hard",
            "Explain dirty reads, non-repeatable reads, and phantom reads, and how transaction isolation levels or MVCC prevent them.",
            "A dirty read sees uncommitted data from another transaction that may later roll back, fixed at Read Committed. A non-repeatable read occurs when re-reading the same row within one transaction returns different values after another transaction commits an update, fixed by Repeatable Read or snapshot MVCC. A phantom read occurs when new rows matching a range predicate appear between two queries, prevented by Serializable isolation or range/predicate locks.",
            [
                ("Dirty reads observe uncommitted changes from concurrent transactions", 1.25, True),
                ("Non-repeatable reads see updated row values when re-reading within the same transaction", 1.25, True),
                ("Phantom reads occur when newly inserted or deleted rows alter a range query result", 1.25, True),
                ("Stronger isolation levels or MVCC snapshots prevent these anomalies with increasing coordination overhead", 1.5, True),
            ],
        ),
        # 5. operating_systems
        _q(
            "sde_os_001",
            r,
            "operating_systems",
            "easy",
            "What is the difference between a process and a thread in an operating system regarding memory space, isolation, and context-switching overhead?",
            "A process is an independent executing program with its own isolated virtual address space and system resources, making inter-process communication heavier and context switches slower. Threads execute within a single process, sharing heap memory and file descriptors while maintaining separate stacks and registers, which makes switching and communication fast but removes memory isolation between threads.",
            [
                ("Processes have isolated virtual memory address spaces and independent resources", 1.5, True),
                ("Threads share the parent process heap and resources while keeping private stacks and registers", 1.5, True),
                ("Thread creation and context switching have lower overhead than process switching", 1.25, True),
            ],
        ),
        _q(
            "sde_os_002",
            r,
            "operating_systems",
            "medium",
            "Compare a mutex and a counting semaphore, and name the four Coffman conditions required for deadlock to occur.",
            "A mutex enforces mutually exclusive access with strict thread ownership—only the thread that acquired it can release it—whereas a counting semaphore tracks a resource count across multiple threads without strict ownership and is often used for signaling or bounded pools. Deadlock occurs only when all four Coffman conditions hold simultaneously: mutual exclusion, hold and wait, no preemption, and circular wait.",
            [
                ("A mutex provides exclusive ownership where only the acquiring thread unlocks it", 1.5, True),
                ("A counting semaphore coordinates up to N concurrent permits or signaling without strict ownership", 1.25, True),
                ("Deadlock requires mutual exclusion, hold and wait, no preemption, and circular wait simultaneously", 1.75, True),
            ],
        ),
        _q(
            "sde_os_003",
            r,
            "operating_systems",
            "hard",
            "How does virtual memory with paging use page tables and the TLB, and what causes thrashing when memory is overcommitted?",
            "Virtual memory gives each process contiguous virtual addresses split into fixed-size pages that the MMU maps via page tables to physical frames, caching recent translations in the fast hardware TLB to avoid extra memory lookups. When the working set of active pages exceeds physical RAM, frequent page faults force constant disk swapping instead of useful execution, a collapse known as thrashing.",
            [
                ("Paging translates virtual pages to physical memory frames via page tables managed by the MMU", 1.5, True),
                ("The TLB caches recent virtual-to-physical translations to keep address lookup fast", 1.25, True),
                ("Thrashing happens when active working sets exceed RAM so constant page faults stall useful CPU work", 1.5, True),
            ],
        ),
        # 6. computer_networks
        _q(
            "sde_net_001",
            r,
            "computer_networks",
            "easy",
            "Compare TCP and UDP in terms of connection setup, reliability guarantees, ordering, and real-world use cases.",
            "TCP is connection-oriented, establishing sessions with a three-way handshake and guaranteeing reliable, ordered, congestion-controlled byte delivery via acknowledgments and retransmissions, making it ideal for HTTP, APIs, and file transfers. UDP is connectionless and lightweight without delivery or ordering guarantees, avoiding handshake and retransmission latency for live video streaming, gaming, and DNS lookups.",
            [
                ("TCP establishes a connection and guarantees ordered reliable delivery with acknowledgments and retransmissions", 1.75, True),
                ("UDP is connectionless and offers low-overhead delivery without ordering or reliability guarantees", 1.5, True),
                ("TCP suits web APIs and file transfer while UDP suits real-time streaming or DNS", 1.0, False),
            ],
        ),
        _q(
            "sde_net_002",
            r,
            "computer_networks",
            "medium",
            "Walk through what happens at the network level from typing a website URL in a browser until the first HTTPS response arrives.",
            "First, the browser resolves the domain name to an IP address using DNS caches or recursive DNS servers. Next, it opens a TCP connection via a three-way handshake and performs a TLS handshake to verify the server certificate and negotiate encryption keys. Finally, the client sends an encrypted HTTP request and receives the server's HTTPS response.",
            [
                ("DNS resolves the hostname into the server IP address", 1.5, True),
                ("Client and server establish a TCP connection via a three-way handshake", 1.25, True),
                ("A TLS handshake authenticates the server and negotiates symmetric session keys", 1.5, True),
                ("An encrypted HTTP request is sent and the HTTPS response is returned", 1.0, False),
            ],
        ),
        _q(
            "sde_net_003",
            r,
            "computer_networks",
            "hard",
            "Compare Layer 4 transport-level load balancing with Layer 7 application-level load balancing, and explain the trade-offs of sticky sessions.",
            "A Layer 4 load balancer routes traffic based solely on IP addresses and TCP or UDP ports without inspecting payload contents, delivering ultra-low latency and high throughput. A Layer 7 load balancer terminates connections and inspects HTTP paths, headers, and cookies for intelligent routing, rate limiting, and TLS termination at slightly higher CPU cost. Sticky sessions pin a client to one backend instance, simplifying legacy in-memory state but hurting horizontal balance and resilience if that instance fails.",
            [
                ("Layer 4 load balancers route packets using IP and port information without inspecting application payloads", 1.5, True),
                ("Layer 7 load balancers parse HTTP headers, URLs, and cookies for content-aware routing", 1.5, True),
                ("Sticky sessions weaken load distribution and fault tolerance compared with external shared session state", 1.5, True),
            ],
        ),
        # 7. problem_solving
        _q(
            "sde_ps_001",
            r,
            "problem_solving",
            "easy",
            "When would you choose a sliding window or two-pointer approach over brute-force nested loops, and how does it improve time complexity?",
            "Sliding window and two-pointer techniques work when arrays or strings have monotonic properties or contiguous subarray constraints that let boundaries advance without re-scanning intermediate elements. Instead of checking every pair or subarray in O(n^2) time, each pointer moves monotonically at most n times, reducing overall time complexity to O(n).",
            [
                ("Two pointers or sliding window avoid redundant nested re-scans over contiguous ranges or ordered sequences", 1.5, True),
                ("Advancing pointers monotonically reduces brute-force O(n^2) time complexity down to O(n)", 1.5, True),
                ("Requires an invariant where shrinking or expanding a window updates state incrementally", 1.25, False),
            ],
        ),
        _q(
            "sde_ps_002",
            r,
            "problem_solving",
            "medium",
            "What distinguishes backtracking from dynamic programming, and when does bottom-up tabulation outperform top-down memoization?",
            "Backtracking systematically explores all feasible choices and undoes steps when enumerating combinations or valid configurations, whereas dynamic programming optimizes or counts problems exhibiting overlapping subproblems and optimal substructure by caching subproblem states. Bottom-up tabulation avoids recursion call-stack overflow and often enables space optimization by keeping only the prior DP row.",
            [
                ("Backtracking searches and undoes choices to enumerate feasible solutions without necessarily reusing identical states", 1.5, True),
                ("Dynamic programming caches solutions to overlapping subproblems with optimal substructure", 1.5, True),
                ("Bottom-up tabulation avoids recursion stack overhead and simplifies rolling memory optimization", 1.25, True),
            ],
        ),
        _q(
            "sde_ps_003",
            r,
            "problem_solving",
            "hard",
            "How do you decide whether an optimization problem can be solved correctly by a greedy algorithm rather than requiring dynamic programming?",
            "A greedy algorithm is valid only when the problem satisfies the greedy choice property alongside optimal substructure, meaning a locally optimal decision can never block reaching a global optimum and can be justified via an exchange argument. If greedy choices conflict later—as in general coin change or 0-1 knapsack—dynamic programming is needed to evaluate competing subproblem combinations.",
            [
                ("Greedy correctness requires the greedy choice property in addition to optimal substructure", 1.5, True),
                ("Exchange arguments or induction help prove a local greedy choice never prevents a global optimum", 1.5, True),
                ("When local choices constrain future states suboptimally, dynamic programming is required to explore combinations", 1.5, True),
            ],
        ),
        # 8. sql (distinct from ds_sql_001..004)
        _q(
            "sde_sql_001",
            r,
            "sql",
            "easy",
            "What is the difference between UNION and UNION ALL in SQL, and how does choosing between them affect query performance?",
            "Both operators combine result sets from SELECT queries with matching column counts and compatible types. UNION deduplicates identical rows across the combined result, which requires sorting or hashing overhead, whereas UNION ALL keeps every row including duplicates and runs significantly faster when duplicates are acceptable or known not to exist.",
            [
                ("UNION combines query results and removes duplicate rows across them", 1.5, True),
                ("UNION ALL retains all combined rows including duplicates", 1.5, True),
                ("UNION ALL is faster because it avoids deduplication sorting or hashing overhead", 1.25, True),
            ],
        ),
        _q(
            "sde_sql_002",
            r,
            "sql",
            "medium",
            "Why does string concatenation in SQL queries create SQL injection vulnerabilities, and how do parameterized queries prevent them?",
            "Concatenating untrusted user input directly into a SQL string lets an attacker inject SQL syntax and keywords that alter the parsed query structure to read, modify, or drop data. Parameterized queries (prepared statements) send the SQL template and bind parameter values separately so the database treats parameters strictly as literal data, never executable SQL code.",
            [
                ("String concatenation allows untrusted input to alter the parsed SQL command structure", 1.5, True),
                ("Parameterized queries separate the SQL statement template from bound parameter values", 1.5, True),
                ("Databases treat bound parameters strictly as literal values rather than executable syntax", 1.5, True),
            ],
        ),
        _q(
            "sde_sql_003",
            r,
            "sql",
            "hard",
            "In a relational database, how does a clustered index differ from a non-clustered index, and why does column order matter in a composite B-tree index?",
            "A clustered index defines the physical storage order of table rows themselves—so a table can have only one clustered index—whereas a non-clustered index stores sorted key copies alongside pointers or primary keys referencing the actual table rows. In a composite B-tree index on columns (A, B), entries sort first by A and then by B, so predicates filtering only on B cannot efficiently use the leftmost prefix.",
            [
                ("A clustered index dictates the physical ordering of table data rows, allowing only one per table", 1.5, True),
                ("A non-clustered index maintains separate key structures pointing back to table rows", 1.5, True),
                ("Composite B-tree indexes obey the leftmost prefix rule so leading column filters are required for efficient scans", 1.5, True),
            ],
        ),
        # 9. system_design
        _q(
            "sde_sys_001",
            r,
            "system_design",
            "easy",
            "What is the difference between vertical scaling and horizontal scaling, and why must application servers be stateless to scale horizontally cleanly?",
            "Vertical scaling adds more CPU, RAM, or disk to a single machine, which hits hardware cost and physical limits and retains a single point of failure. Horizontal scaling adds more server instances behind a load balancer for higher capacity and fault tolerance; keeping app servers stateless—storing session state externally in Redis or a database—lets any server handle any request.",
            [
                ("Vertical scaling upgrades a single server's hardware and faces physical ceilings and single-point failure risk", 1.5, True),
                ("Horizontal scaling distributes traffic across multiple independent instances for capacity and redundancy", 1.5, True),
                ("Stateless application servers externalize session state so load balancers can route any request anywhere", 1.5, True),
            ],
        ),
        _q(
            "sde_sys_002",
            r,
            "system_design",
            "medium",
            "Explain the cache-aside pattern, what a cache stampede (thundering herd) is, and common ways to mitigate hot-key expiration spikes.",
            "In cache-aside, the application checks the cache first, falls back to the database on a cache miss, writes the fetched result into the cache with a TTL, and returns it. When a popular hot key expires simultaneously under heavy concurrency, hundreds of requests miss at once and hammer the database—a cache stampede—which can be mitigated via per-key request coalescing (single-flight locks), jittered TTLs, or early background refresh.",
            [
                ("Cache-aside reads from cache first, loads from the database on misses, and populates the cache", 1.5, True),
                ("A cache stampede occurs when many concurrent requests miss an expired hot key and overwhelm the database", 1.5, True),
                ("Mitigations include per-key single-flight locking, randomized TTL jitter, or proactive refresh", 1.25, True),
            ],
        ),
        _q(
            "sde_sys_003",
            r,
            "system_design",
            "hard",
            "Explain how the CAP theorem constrains distributed data stores during a network partition, and why consistent hashing helps partition caches or shards.",
            "The CAP theorem states that when a network partition occurs in a distributed system, nodes cannot communicate reliably, forcing a choice between returning consistent linearizable reads/writes (CP, rejecting or blocking requests on minority partitions) or remaining available with potentially stale reads (AP). Consistent hashing maps both servers and keys onto a circular hash ring so adding or removing a node moves only O(K/N) keys instead of invalidating almost the entire key space.",
            [
                ("During a network partition a distributed store must trade off strict consistency against availability", 1.75, True),
                ("Consistent hashing places nodes and keys on a hash ring to handle dynamic scaling", 1.25, True),
                ("Adding or removing a node under consistent hashing remaps only a small fraction of keys rather than all keys", 1.5, True),
            ],
        ),
    ]


def build_ai_engineer_questions() -> list[Question]:
    r = "ai_engineer"
    return [
        # 1. ai_fundamentals
        _q(
            "ai_fund_001",
            r,
            "ai_fundamentals",
            "easy",
            "Compare rule-based symbolic AI systems with statistical machine learning approaches in terms of maintainability, edge cases, and data requirements.",
            "Rule-based symbolic systems rely on explicit human-written logic, making them transparent and effective with zero training data when rules are crisp, though they become brittle and hard to maintain as edge cases multiply. Statistical ML learns patterns from labeled or unlabeled examples and handles messy ambiguity better, at the cost of requiring representative data and offering less direct rule control.",
            [
                ("Symbolic rule-based systems encode explicit logic and need little training data when domains are structured", 1.5, True),
                ("Rule-based systems grow brittle and hard to maintain when unforeseen edge cases proliferate", 1.25, True),
                ("Statistical ML generalizes across messy data patterns using training datasets rather than manual rules", 1.5, True),
            ],
        ),
        _q(
            "ai_fund_002",
            r,
            "ai_fundamentals",
            "medium",
            "How does the A* search algorithm use heuristics compared with Dijkstra's algorithm, and what makes a heuristic admissible?",
            "Dijkstra explores nodes ordered strictly by cumulative path cost g(n), whereas A* ranks nodes using f(n) = g(n) + h(n), adding an estimated heuristic cost h(n) toward the goal to steer exploration efficiently. A heuristic is admissible if it never overestimates the true remaining cost to the goal, which guarantees A* still returns an optimal shortest path.",
            [
                ("A* prioritizes nodes by combining actual path cost g(n) with a goal-directed heuristic estimate h(n)", 1.5, True),
                ("Dijkstra expands strictly by cumulative cost g(n) without a target heuristic", 1.25, False),
                ("An admissible heuristic never overestimates true remaining cost so A* preserves optimality", 1.75, True),
            ],
        ),
        _q(
            "ai_fund_003",
            r,
            "ai_fundamentals",
            "hard",
            "Explain the exploration-exploitation trade-off in sequential decision systems and compare epsilon-greedy with Upper Confidence Bound or Thompson sampling.",
            "Sequential decision agents must balance exploiting currently highest-reward actions against exploring uncertain actions that could yield higher long-term payoffs. Epsilon-greedy explores uniformly at random with probability epsilon regardless of uncertainty, whereas UCB picks actions maximizing mean reward plus an uncertainty bonus and Thompson sampling draws actions proportionally to posterior reward distributions, allocating exploration intelligently to uncertain arms.",
            [
                ("Exploitation chooses the current best-known option while exploration tests uncertain actions for better long-term rewards", 1.5, True),
                ("Epsilon-greedy explores randomly without accounting for how uncertain each option is", 1.25, True),
                ("UCB and Thompson sampling direct exploration specifically toward actions with high uncertainty", 1.5, True),
            ],
        ),
        # 2. machine_learning
        _q(
            "ai_ml_001",
            r,
            "machine_learning",
            "easy",
            "What is the difference between parametric and non-parametric machine learning models in assumptions, training speed, and data scaling?",
            "Parametric models such as linear or logistic regression assume a fixed functional form and a constant number of parameters independent of dataset size, making training fast but risking underfitting if reality violates the assumption. Non-parametric models such as decision trees or k-NN grow capacity with training data, capturing flexible shapes while demanding more memory, data, and regularization.",
            [
                ("Parametric models use a fixed number of parameters under explicit structural assumptions", 1.5, True),
                ("Non-parametric models allow complexity to scale with training data without strong functional assumptions", 1.5, True),
                ("Parametric models risk underfitting complex relationships while non-parametric models risk overfitting or higher memory use", 1.25, False),
            ],
        ),
        _q(
            "ai_ml_002",
            r,
            "machine_learning",
            "medium",
            "Why can raw classifier confidence scores be poorly calibrated, and how do Platt scaling or isotonic regression fix probability calibration?",
            "Many classifiers such as SVMs, Naive Bayes, or deep neural networks rank predictions well without outputting true empirical probabilities, often producing overconfident extremes or shifted margins. Post-hoc calibration fits a monotonic mapping on held-out validation logits—Platt scaling fits a parametric sigmoid (strong on small validation sets), while isotonic regression fits a flexible non-parametric step function when sufficient calibration data exists.",
            [
                ("Classifier scores may rank well without matching true empirical event frequencies", 1.5, True),
                ("Platt scaling fits a logistic sigmoid over raw scores on held-out data", 1.25, True),
                ("Isotonic regression learns a non-parametric monotonic mapping when enough calibration samples are available", 1.25, True),
            ],
        ),
        _q(
            "ai_ml_003",
            r,
            "machine_learning",
            "hard",
            "When labeled data is expensive, how do active learning and uncertainty sampling select which unlabeled examples humans should annotate next?",
            "Instead of labeling random samples, active learning runs a current model over an unlabeled pool and queries human annotators only for the highest-value examples, cutting annotation cost. Uncertainty sampling targets examples near the decision boundary—such as low margin or high prediction entropy—often paired with diversity sampling so queries do not cluster around redundant outliers.",
            [
                ("Active learning prioritizes querying human labels for the most informative unlabeled instances", 1.5, True),
                ("Uncertainty sampling selects samples near decision boundaries such as maximum entropy or smallest margin", 1.5, True),
                ("Combining uncertainty with diversity avoids repeatedly labeling redundant outliers", 1.25, False),
            ],
        ),
        # 3. deep_learning
        _q(
            "ai_dl_001",
            r,
            "deep_learning",
            "easy",
            "Why are non-linear activation functions essential in multi-layer neural networks, and what does backpropagation actually compute?",
            "Without non-linear activations like ReLU or GELU, stacking multiple linear layers algebraically collapses into a single linear transformation that cannot represent non-linear decision boundaries. Backpropagation applies the chain rule backward from the loss function to compute exact gradients of loss with respect to every learnable weight and bias.",
            [
                ("Without non-linear activations, stacked dense layers collapse into an equivalent single linear map", 1.75, True),
                ("Non-linearities enable neural networks to approximate complex non-linear boundaries", 1.25, True),
                ("Backpropagation computes gradients of the loss with respect to weights using the chain rule", 1.5, True),
            ],
        ),
        _q(
            "ai_dl_002",
            r,
            "deep_learning",
            "medium",
            "Compare Batch Normalization and Layer Normalization in normalization dimensions, batch-size dependence, and why Transformers prefer LayerNorm or RMSNorm.",
            "Batch Normalization normalizes each feature channel across all samples in a mini-batch, making it sensitive to small batch sizes and requiring running statistics for inference. Layer Normalization normalizes across the hidden feature dimensions independently for each single token or example, removing batch-size dependence and working cleanly for variable-length sequences in Transformers.",
            [
                ("BatchNorm normalizes each channel across examples in the mini-batch and tracks running stats at inference", 1.5, True),
                ("LayerNorm normalizes across feature dimensions independently within each sample or token", 1.5, True),
                ("Transformers favor LayerNorm or RMSNorm because sequence lengths and micro-batch sizes fluctuate without affecting token stats", 1.25, True),
            ],
        ),
        _q(
            "ai_dl_003",
            r,
            "deep_learning",
            "hard",
            "How does Low-Rank Adaptation (LoRA) reduce memory and compute during LLM fine-tuning compared with full fine-tuning, and when would you still choose full fine-tuning?",
            "LoRA freezes the pre-trained base model weights and injects small trainable low-rank matrix pairs (A and B) alongside attention or MLP projections, slashing optimizer-state VRAM and enabling multiple lightweight task adapters to share one base model. Full fine-tuning remains useful when adapting to drastically unfamiliar domains, new languages, or large-scale behavioral shifts where low-rank capacity is too constrained.",
            [
                ("LoRA freezes pre-trained weights and trains low-rank decomposition matrices rather than all parameters", 1.75, True),
                ("Freezing base weights drastically shrinks optimizer and gradient VRAM usage during fine-tuning", 1.5, True),
                ("Full fine-tuning is still preferred for major domain, language, or representation shifts where low-rank capacity bottlenecks", 1.25, False),
            ],
        ),
        # 4. neural_networks
        _q(
            "ai_nn_001",
            r,
            "neural_networks",
            "easy",
            "Why do convolutional neural networks outperform dense feed-forward networks on image or spatial grid data?",
            "Dense layers flatten pixels into giant vectors, exploding parameter counts and losing 2D neighborhood structure. Convolutional layers share small local kernel weights across the image, enforcing translation equivariance and drastically reducing parameters while capturing local edges that compose hierarchically into complex visual concepts.",
            [
                ("Convolutions exploit local spatial neighborhoods instead of flattening pixels into unstructured vectors", 1.5, True),
                ("Weight sharing across spatial positions dramatically reduces parameter count compared with dense layers", 1.5, True),
                ("Convolutional filters provide translation equivariance and hierarchical feature extraction", 1.25, False),
            ],
        ),
        _q(
            "ai_nn_002",
            r,
            "neural_networks",
            "medium",
            "What problem do residual skip connections solve in very deep neural networks, and how do they help gradient flow?",
            "Very deep plain networks suffer from degradation and vanishing gradients where stacking additional layers actually increases training error because optimization struggles to pass gradients cleanly backward. Adding an identity shortcut y = F(x) + x lets layers learn incremental residuals around identity and gives gradients an uninterrupted additive highway back to earlier layers.",
            [
                ("Skip connections mitigate vanishing gradients and network degradation in deep architectures", 1.5, True),
                ("Adding input x directly to block output F(x) allows layers to learn residual modifications around identity", 1.5, True),
                ("Identity shortcuts create direct additive paths for gradients during backpropagation", 1.25, True),
            ],
        ),
        _q(
            "ai_nn_003",
            r,
            "neural_networks",
            "hard",
            "Explain how scaled dot-product self-attention computes context-aware token representations using queries, keys, and values, and why scaling by square root of dk matters.",
            "Each token projects into a query, key, and value vector; dot products between a query and all keys measure pairwise relevance scores, which pass through softmax to weight the corresponding value vectors into a contextualized representation. Dividing dot products by the square root of key dimension dk prevents dot-product variance from growing large with dimension and pushing softmax into tiny-gradient saturation regions.",
            [
                ("Self-attention computes similarity weights between query and key vectors to take a softmax-weighted sum of values", 1.75, True),
                ("It dynamically models interactions across sequence positions regardless of distance", 1.0, False),
                ("Dividing by sqrt(d_k) keeps dot-product magnitudes bounded so softmax avoids vanishing gradients", 1.75, True),
            ],
        ),
        # 5. nlp
        _q(
            "ai_nlp_001",
            r,
            "nlp",
            "easy",
            "Why do modern NLP systems use subword tokenizers like BPE instead of fixed word-level or character-level vocabularies?",
            "Word-level vocabularies explode in size and fail on rare, misspelled, or compound words by collapsing them into unknown tokens. Character-level sequences avoid unknown words but make sequences very long and harder to model. Subword tokenizers like BPE keep common words intact while splitting rare words into frequent meaningful pieces, balancing vocabulary size and sequence length with zero unknown tokens.",
            [
                ("Word vocabularies grow huge and suffer from out-of-vocabulary unknown tokens on rare or new words", 1.5, True),
                ("Character tokenization handles any word but creates excessively long sequences", 1.25, True),
                ("Subword algorithms like BPE merge frequent fragments to balance vocabulary size and open-vocabulary coverage", 1.5, True),
            ],
        ),
        _q(
            "ai_nlp_002",
            r,
            "nlp",
            "medium",
            "Compare a bi-encoder and a cross-encoder architecture in accuracy, latency, and where each fits in a two-stage search or evaluation pipeline.",
            "A bi-encoder embeds queries and candidate passages separately, allowing passage vectors to be pre-computed and searched over millions of items in milliseconds via vector indices, though no cross-token interaction happens before the dot product. A cross-encoder feeds the query and passage together through full self-attention for much stronger interaction accuracy, making it slow at large scale and ideal as a second-stage reranker on top-K retrieved candidates.",
            [
                ("Bi-encoders encode query and document independently so embeddings can be pre-indexed for fast search", 1.5, True),
                ("Cross-encoders attend jointly across query and document tokens for higher accuracy at higher compute cost", 1.5, True),
                ("Two-stage pipelines use bi-encoders for fast initial retrieval and cross-encoders to rerank top candidates", 1.5, True),
            ],
        ),
        _q(
            "ai_nlp_003",
            r,
            "nlp",
            "hard",
            "Why is cosine similarity over sentence embeddings insufficient for detecting factual contradictions, and how do NLI cross-encoders address this?",
            "Cosine similarity measures topical relatedness in embedding space, so a true statement and its direct negation—like 'tuples are immutable' versus 'tuples are mutable'—share almost identical words and score near high similarity. Natural Language Inference cross-encoders jointly attend over premise and hypothesis tokens and classify explicit logical relationships into entailment, contradiction, or neutral.",
            [
                ("Embedding cosine similarity captures shared topic and wording rather than logical truth or negation flips", 1.5, True),
                ("Contradictory statements often have high embedding similarity because they share domain vocabulary", 1.5, True),
                ("NLI cross-encoders compare premise and hypothesis jointly to distinguish entailment, neutral, and contradiction", 1.5, True),
            ],
        ),
        # 6. llms
        _q(
            "ai_llm_001",
            r,
            "llms",
            "easy",
            "Explain the three main training stages of modern instruction-following LLMs: pre-training, supervised fine-tuning (SFT), and preference alignment.",
            "Autoregressive pre-training teaches broad world knowledge and language modeling from massive unlabeled corpora via next-token prediction. Supervised fine-tuning trains the model on curated prompt-response demonstrations so it follows instructions and chat formats. Preference alignment such as RLHF or DPO optimizes responses toward human preferences for helpfulness, safety, and tone over dispreferred alternatives.",
            [
                ("Pre-training builds general language and world representations via self-supervised next-token prediction", 1.5, True),
                ("Supervised fine-tuning adapts the model to instruction following using curated prompt-response pairs", 1.5, True),
                ("Preference alignment like RLHF or DPO steers outputs toward preferred helpful and safe behaviors", 1.5, True),
            ],
        ),
        _q(
            "ai_llm_002",
            r,
            "llms",
            "medium",
            "What is KV caching during autoregressive LLM decoding, and how do temperature and top-p nucleus sampling control output diversity?",
            "During autoregressive token generation, previous tokens' key and value tensors in self-attention do not change, so KV caching stores them in memory instead of recomputing them at every new token step. At sampling time, temperature rescales logits before softmax—lower makes peaks sharper and more deterministic, higher flattens probabilities—while top-p truncates sampling to the smallest token set whose cumulative probability reaches p.",
            [
                ("KV caching stores past attention key and value tensors so prior tokens are not recomputed on each decoding step", 1.5, True),
                ("Temperature scales logits to sharpen deterministic picks or flatten distributions for more randomness", 1.5, True),
                ("Top-p sampling restricts token choices dynamically to the smallest cumulative probability mass reaching p", 1.25, True),
            ],
        ),
        _q(
            "ai_llm_003",
            r,
            "llms",
            "hard",
            "Why can stuffing excessive irrelevant text into a large LLM context window still degrade answer accuracy, and what strategies mitigate context overload?",
            "Even when a model technically accepts 100k+ tokens, distracting or conflicting passages increase attention dilution—sometimes surfacing as lost-in-the-middle errors—while inflating latency and token cost. Teams mitigate this by retrieving and reranking only high-signal snippets, compressing or summarizing history, and keeping system instructions and key evidence clear and well-structured.",
            [
                ("Large noisy contexts cause attention distraction and lost-in-the-middle accuracy drops", 1.5, True),
                ("Unnecessary context increases time-to-first-token latency and inference cost", 1.25, True),
                ("Mitigations include targeted retrieval with reranking, prompt hygiene, and context pruning or summarization", 1.5, True),
            ],
        ),
        # 7. rag
        _q(
            "ai_rag_001",
            r,
            "rag",
            "easy",
            "What problems does Retrieval-Augmented Generation (RAG) solve compared with relying solely on an LLM's pre-trained weights or fine-tuning?",
            "Pre-trained LLMs freeze knowledge at a training cutoff, lack access to private proprietary documents, and can hallucinate plausible-sounding falsehoods. RAG injects freshly retrieved relevant passages into the prompt at inference time, enabling up-to-date answers, private enterprise search, source citations, and easier knowledge updates without expensive model retraining.",
            [
                ("RAG grounds generation on external private or up-to-date documents unavailable during pre-training", 1.5, True),
                ("Retrieved evidence enables source citations and reduces ungrounded hallucinations", 1.5, True),
                ("Updating the knowledge base only requires re-indexing documents instead of retraining the LLM", 1.25, True),
            ],
        ),
        _q(
            "ai_rag_002",
            r,
            "rag",
            "medium",
            "How do chunking strategy, hybrid BM25-plus-dense search, and cross-encoder reranking each impact RAG retrieval quality?",
            "Chunk size and overlap determine whether retrieved segments retain complete surrounding context without diluting embedding focus with unrelated topics. Combining sparse lexical search like BM25 with dense vector embeddings catches both exact identifier or acronym matches and semantic paraphrases. A cross-encoder reranker then scores the merged top candidates finely before sending the best few passages to the LLM.",
            [
                ("Chunk size and overlap balance preserving local context against keeping embeddings focused", 1.5, True),
                ("Hybrid search combines sparse exact-keyword matching like BM25 with dense semantic similarity", 1.5, True),
                ("Reranking applies a slower cross-encoder over candidate passages to improve final prompt precision", 1.5, True),
            ],
        ),
        _q(
            "ai_rag_003",
            r,
            "rag",
            "hard",
            "How do you evaluate a RAG pipeline by separating retrieval quality from grounded generation faithfulness?",
            "Evaluating only end-to-end answers hides whether errors stemmed from bad search or bad generation. Retrieval should be measured separately using metrics like Recall@k, MRR, or nDCG against gold relevant passages. Generation should then be scored on faithfulness—whether claims are entailed by retrieved context without hallucination—and answer relevance to the user query.",
            [
                ("Separating retrieval and generation metrics diagnoses whether search or LLM synthesis failed", 1.5, True),
                ("Retrieval quality uses ranking and recall metrics such as Recall@k, MRR, or nDCG", 1.5, True),
                ("Generation quality checks faithfulness against retrieved context and relevance to the question", 1.5, True),
            ],
        ),
        # 8. vector_databases
        _q(
            "ai_vdb_001",
            r,
            "vector_databases",
            "easy",
            "Why do vector databases rely on approximate nearest neighbor (ANN) search algorithms instead of exact brute-force search at scale?",
            "Exact k-NN compares a query vector against every stored embedding linearly in O(N * d), which becomes prohibitively slow and expensive across millions of high-dimensional vectors. ANN structures organize vectors into navigable graphs or clusters to prune most candidates, trading a tiny controlled drop in recall for orders-of-magnitude lower search latency.",
            [
                ("Brute-force exact search scales linearly with corpus size and dimension and exceeds real-time latency budgets", 1.5, True),
                ("ANN indices prune the search space via graphs, trees, or clusters for millisecond queries", 1.5, True),
                ("ANN trades minor recall loss for dramatic improvements in search speed and throughput", 1.25, True),
            ],
        ),
        _q(
            "ai_vdb_002",
            r,
            "vector_databases",
            "medium",
            "Compare HNSW graph indexing with IVF-PQ inverted file quantization in memory footprint, build time, and recall-latency trade-offs.",
            "HNSW builds multi-layer proximity graphs that deliver top recall and sub-10ms query speed, but keeping full vectors plus graph links in RAM consumes substantial memory and slows indexing. IVF-PQ partitions vectors into Voronoi clusters and compresses residual vectors with Product Quantization, cutting RAM dramatically at the cost of slight quantization accuracy loss.",
            [
                ("HNSW achieves high recall and very low query latency using layered proximity graphs", 1.5, True),
                ("HNSW demands larger memory footprints to store uncompressed vectors and graph edges", 1.25, True),
                ("IVF-PQ reduces memory footprint substantially via clustering and product quantization with slight recall trade-off", 1.5, True),
            ],
        ),
        _q(
            "ai_vdb_003",
            r,
            "vector_databases",
            "hard",
            "Explain the pitfall of naive post-filtering in vector search with restrictive metadata filters, and how single-stage filtered indexing avoids empty results.",
            "In naive post-filtering, the vector engine fetches top-K nearest neighbors globally and then discards items failing metadata predicates like tenant ID or date range; if filters are selective, almost all K results get dropped, returning too few or zero matches. Single-stage pre-filtering or filter-aware HNSW traversal evaluates filter predicates during candidate exploration so all K slots come from eligible records.",
            [
                ("Post-filtering retrieves top-K vectors globally before applying metadata filters, risking sparse or empty results on selective filters", 1.75, True),
                ("Pre-filtering or inline filtered graph traversal enforces metadata constraints while exploring neighbors", 1.5, True),
                ("Filter-aware search preserves both accurate K result counts and low query latency", 1.0, False),
            ],
        ),
        # 9. prompt_engineering
        _q(
            "ai_pe_001",
            r,
            "prompt_engineering",
            "easy",
            "What is the difference between zero-shot and few-shot prompting, and when do concrete few-shot examples improve reliability most?",
            "Zero-shot prompting provides only instructions and the input task without worked examples, keeping prompts short and token-cheap for straightforward tasks. Few-shot prompting includes a handful of curated input-output demonstrations inside the prompt, sharply improving formatting adherence, edge-case classification consistency, and domain style alignment when rules alone leave ambiguity.",
            [
                ("Zero-shot prompts rely strictly on instructions without sample input-output demonstrations", 1.5, True),
                ("Few-shot prompts supply curated examples in context to demonstrate desired patterns and edge behavior", 1.5, True),
                ("Few-shot examples boost consistency on structured formats, nuanced classification, and domain tone", 1.25, False),
            ],
        ),
        _q(
            "ai_pe_002",
            r,
            "prompt_engineering",
            "medium",
            "Why do production AI applications use JSON Schema validation or constrained decoding instead of asking nicely for JSON and parsing with regex?",
            "Natural language prompts alone cannot guarantee valid syntax—models may prepend prose, drop required keys, or output invalid types under edge inputs, breaking regex parsers in production. Combining JSON Schema constrained decoding (or grammar-guided sampling) with server-side schema validation (such as Pydantic) guarantees valid machine-readable structures and clean error recovery.",
            [
                ("Unconstrained prompting still risks markdown wrappers, missing keys, or type errors that break regex parsers", 1.5, True),
                ("Constrained decoding restricts next-token masks so outputs conform structurally to a schema", 1.5, True),
                ("Pairing schema constraints with server-side validation ensures strict programmatic contracts", 1.25, True),
            ],
        ),
        _q(
            "ai_pe_003",
            r,
            "prompt_engineering",
            "hard",
            "What is indirect prompt injection in RAG or agentic systems, and why must untrusted retrieved content never share system-level authority?",
            "Indirect prompt injection happens when malicious instructions embedded inside external web pages, emails, or retrieved documents trick an LLM into overriding developer instructions—such as exfiltrating secrets via tool calls. Because LLMs struggle to strictly separate instructions from text in one flat prompt, apps must enforce deterministic authorization checks, tool allowlists, and user confirmations outside the LLM.",
            [
                ("Indirect prompt injection embeds adversarial instructions inside retrieved external data rather than the direct user message", 1.75, True),
                ("Mixing untrusted text with trusted system prompts risks unauthorized tool execution or data leakage", 1.5, True),
                ("Access controls, schema checks, and confirmation gates must be enforced deterministically outside the LLM", 1.5, True),
            ],
        ),
        # 10. ai_app_development
        _q(
            "ai_app_001",
            r,
            "ai_app_development",
            "easy",
            "Walk through how structured function or tool calling works end-to-end between an application server, an LLM, and an external API or database.",
            "First, the application sends the conversation alongside typed JSON tool schemas describing available functions and parameters. Instead of answering directly, the LLM emits a structured tool-call request naming the function and JSON arguments. The application server validates and executes the real API or database call locally, appends the tool result back into the context, and lets the LLM generate the final grounded response.",
            [
                ("The application declares typed tool definitions and schemas alongside the prompt", 1.25, True),
                ("The LLM emits a structured function name and arguments rather than executing external code itself", 1.5, True),
                ("The backend validates and executes the real tool, returns results to the model, and gets a grounded final answer", 1.5, True),
            ],
        ),
        _q(
            "ai_app_002",
            r,
            "ai_app_development",
            "medium",
            "Why should production AI applications combine schema validation, guardrails, and deterministic fallbacks instead of trusting raw LLM outputs?",
            "LLMs are stochastic and sensitive to latency spikes, provider outages, and unexpected phrasing, so raw outputs can violate business rules, leak restricted facts, or fail to parse. Guardrails inspect outputs before delivery, strict schemas catch malformed payloads, and deterministic fallbacks guarantee safe graceful degradation whenever the model errors, times out, or breaks policy.",
            [
                ("LLM outputs are probabilistic and prone to occasional formatting errors, hallucinations, or latency timeouts", 1.5, True),
                ("Post-generation guardrails and schema validators verify policy and structural invariants before responses reach users", 1.5, True),
                ("Deterministic fallbacks keep the application safe and responsive during model failures or guardrail trips", 1.5, True),
            ],
        ),
        _q(
            "ai_app_003",
            r,
            "ai_app_development",
            "hard",
            "How do you build reliable automated evaluations for multi-step AI workflows or agents beyond checking only the final text output?",
            "End-to-end text grading hides infinite loops, wrong tool calls, or wasted tokens, so agent evals record full execution trajectories including tool selection, arguments, intermediate states, and step counts. Teams combine deterministic code assertions (schema validity, state mutations, tool correctness) with calibrated LLM-as-judge or reference rubrics across golden and adversarial test suites in CI.",
            [
                ("Multi-step agent evals track full trajectories including tool selection, arguments, latency, and loop bounds", 1.5, True),
                ("Deterministic assertions verify side effects, state transitions, and schema invariants cleanly", 1.5, True),
                ("Automated regression suites cover golden paths and adversarial edge cases across code updates", 1.25, False),
            ],
        ),
        # 11. model_deployment
        _q(
            "ai_dep_001",
            r,
            "model_deployment",
            "easy",
            "Why do LLM applications stream tokens over Server-Sent Events or WebSockets instead of waiting for blocking full responses?",
            "Generating hundreds of tokens can take several seconds, so waiting for completion makes the UI feel frozen and risks gateway timeouts. Streaming tokens incrementally over SSE or WebSockets cuts Time-to-First-Token drastically, improves perceived responsiveness, and lets users cancel unwanted responses early.",
            [
                ("Streaming slashes Time-to-First-Token so users see partial output immediately instead of waiting for full generation", 1.5, True),
                ("Long blocking LLM requests worsen perceived responsiveness and risk HTTP timeout failures", 1.25, True),
                ("SSE or WebSockets allow incremental rendering and early user cancellation", 1.25, False),
            ],
        ),
        _q(
            "ai_dep_002",
            r,
            "model_deployment",
            "medium",
            "Compare post-training quantization (such as INT8 or INT4) with knowledge distillation for lowering deep learning inference cost.",
            "Post-training quantization reduces numerical precision of an existing model's weights and activations from FP16/FP32 to INT8 or INT4, cutting memory bandwidth and footprint quickly with minimal retraining. Knowledge distillation trains a smaller student architecture to mimic a larger teacher model's outputs or hidden distributions, yielding structural speedups at higher upfront training cost.",
            [
                ("Quantization lowers bit precision of weights or activations to cut memory and boost throughput with little or no retraining", 1.5, True),
                ("Knowledge distillation trains a compact student network to replicate a larger teacher's behavior", 1.5, True),
                ("Distillation modifies model architecture for structural speedups while quantization preserves the original architecture", 1.25, False),
            ],
        ),
        _q(
            "ai_dep_003",
            r,
            "model_deployment",
            "hard",
            "How do continuous (iteration-level) batching and PagedAttention improve GPU utilization in high-throughput LLM serving?",
            "Static batching waits for the longest prompt in a batch to finish generating before admitting new requests, leaving GPU compute idle as shorter sequences finish early. Continuous batching inserts newly arrived requests at every decoding step as soon as any sequence completes. PagedAttention stores KV caches in non-contiguous fixed-size blocks like OS virtual memory, eliminating internal fragmentation and fitting far larger active batches in VRAM.",
            [
                ("Continuous batching schedules requests per token iteration so finished slots are refilled immediately without waiting for slow peers", 1.75, True),
                ("PagedAttention manages KV cache memory in non-contiguous pages to avoid pre-allocation fragmentation", 1.75, True),
                ("Together they raise active GPU batch sizes, throughput, and VRAM efficiency dramatically", 1.0, False),
            ],
        ),
    ]


def build_ml_engineer_questions() -> list[Question]:
    r = "ml_engineer"
    return [
        # 1. python
        _q(
            "mle_py_001",
            r,
            "python",
            "easy",
            "Why are vectorized NumPy operations dramatically faster than native Python loops for numerical feature computation?",
            "Native Python loops execute dynamic type checks, pointer indirection, and bytecode dispatch on every scalar element. Vectorized NumPy operations delegate array math to contiguous typed C loops that leverage CPU SIMD instructions and avoid per-element Python interpreter overhead.",
            [
                ("Python loops incur per-element interpreter dispatch and dynamic type-checking overhead", 1.5, True),
                ("NumPy executes operations in compiled C over contiguous typed memory buffers", 1.5, True),
                ("Contiguous homogeneous layouts exploit CPU cache locality and SIMD vector instructions", 1.25, False),
            ],
        ),
        _q(
            "mle_py_002",
            r,
            "python",
            "medium",
            "Why is Python's pickle risky for shipping ML models to production, and what safer serialization alternatives would you use instead?",
            "Pickle can execute arbitrary Python code upon deserialization, creating remote code execution risks if model artifacts are tampered with, and breaks easily across Python or scikit-learn library versions. Production teams prefer data-only formats like safetensors for tensor weights, ONNX for cross-runtime graphs, or locked versions with strict checksum/signature verification.",
            [
                ("Deserializing untrusted pickle files can execute arbitrary malicious code", 1.75, True),
                ("Pickle formats couple tightly to exact Python and library versions across environments", 1.25, True),
                ("Safer alternatives include safetensors, ONNX, or signed version-pinned artifacts", 1.5, True),
            ],
        ),
        _q(
            "mle_py_003",
            r,
            "python",
            "hard",
            "How do you diagnose and fix high memory usage or preprocessing bottlenecks in a Python ML inference service running under strict RAM limits?",
            "Start by profiling RSS allocation and request latency with memory profilers or tracemalloc alongside CPU timing to isolate whether weights, duplicated worker processes, or feature frames dominate memory. Common fixes include loading shared models once per process, limiting worker forks on tight RAM, downcasting float64 to float32, replacing bulky runtime libraries, and disabling unused NLP pipeline components like NER.",
            [
                ("Profile RSS memory and stage latencies first to pinpoint model weights, worker duplication, or intermediate tensors", 1.5, True),
                ("Load singleton model artifacts once and size worker processes carefully to avoid multiplying model RAM", 1.5, True),
                ("Trim unused pipeline stages, stream batches, or downcast numeric arrays to reduce peak memory footprint", 1.25, True),
            ],
        ),
        # 2. ml_algorithms
        _q(
            "mle_algo_001",
            r,
            "ml_algorithms",
            "easy",
            "Compare logistic regression and gradient boosted decision trees for tabular prediction problems regarding non-linearity, interpretability, and preprocessing.",
            "Logistic regression learns linear boundaries in feature space, making feature weights directly interpretable and requiring feature scaling plus careful interaction engineering. Gradient boosted trees capture arbitrary non-linear feature interactions automatically, tolerate unscaled monotonic features and missing values cleanly, and typically score higher on messy tabular datasets at higher complexity.",
            [
                ("Logistic regression assumes additive linear relationships and requires scaling and explicit interaction features", 1.5, True),
                ("Gradient boosted trees model non-linear interactions natively and are largely invariant to monotonic feature scaling", 1.5, True),
                ("Logistic regression offers direct coefficient interpretability while GBDTs generally maximize tabular predictive accuracy", 1.25, False),
            ],
        ),
        _q(
            "mle_algo_002",
            r,
            "ml_algorithms",
            "medium",
            "How do bagging (such as Random Forest) and sequential gradient boosting differ in tree training, bias-variance reduction, and noise sensitivity?",
            "Bagging trains deep trees independently in parallel on bootstrap samples and averages predictions, primarily reducing variance while tolerating label noise well. Gradient boosting grows shallow trees sequentially where each tree fits negative gradients (residual errors) of prior trees, reducing both bias and variance at the risk of overfitting noisy labels or outliers unless regularized.",
            [
                ("Bagging builds independent parallel trees on bootstrap samples to reduce variance", 1.5, True),
                ("Boosting builds trees sequentially to correct prior residual errors and reduce bias", 1.5, True),
                ("Boosting is more sensitive to noisy labels and outliers and requires careful learning-rate and depth regularization", 1.25, True),
            ],
        ),
        _q(
            "mle_algo_003",
            r,
            "ml_algorithms",
            "hard",
            "When training classifiers on highly imbalanced production data, compare class weighting, resampling, and threshold tuning, including how resampling impacts predicted probabilities.",
            "Resampling (oversampling minorities or undersampling majorities) shifts the training class prior, which alters model focus on rare examples but biases raw predicted probabilities upward toward the resampled ratio—requiring recalibration before using outputs as true risk estimates. Class weighting adjusts loss gradients cleanly, while decision-threshold tuning leaves calibrated probabilities intact and directly optimizes business precision-recall costs.",
            [
                ("Oversampling or undersampling distorts class priors and causes models to output over-inflated minority probabilities", 1.75, True),
                ("Probability recalibration is required if resampled models must emit true risk probabilities", 1.25, True),
                ("Decision-threshold tuning optimizes precision-recall trade-offs without distorting underlying probability calibration", 1.5, True),
            ],
        ),
        # 3. feature_engineering
        _q(
            "mle_fe_001",
            r,
            "feature_engineering",
            "easy",
            "Why must feature scalers, imputers, and encoders be fit exclusively inside training folds using a pipeline rather than on the full dataset before splitting?",
            "Fitting scalers, mean imputers, or encoders on the entire dataset leaks test-set distribution statistics such as global mean, variance, or rare categories into training features. Wrapping preprocessing inside a scikit-learn Pipeline ensures statistics are learned solely from each training fold and applied unchanged to validation and test splits.",
            [
                ("Fitting preprocessors on the full dataset leaks validation or test distribution statistics into training", 1.75, True),
                ("Pipelines fit transformers strictly on training data and only call transform on validation or test folds", 1.5, True),
                ("Preventing preprocessing leakage yields honest generalization estimates", 1.0, False),
            ],
        ),
        _q(
            "mle_fe_002",
            r,
            "feature_engineering",
            "medium",
            "How does target encoding handle high-cardinality categorical features, and what out-of-fold smoothing safeguards prevent target leakage?",
            "Target encoding replaces each category with the empirical target average for that category instead of creating thousands of sparse one-hot columns. Computing target means directly on the training rows leaks labels into features and overfits rare categories, so production encoders compute statistics strictly out-of-fold and apply Bayesian smoothing toward the global target mean.",
            [
                ("Target encoding maps categories to average target statistics without exploding high-cardinality feature dimensions", 1.5, True),
                ("In-fold computation leaks labels directly, requiring out-of-fold cross-fitting on training data", 1.5, True),
                ("Smoothing blends rare category estimates toward the global prior mean to curb variance and overfitting", 1.5, True),
            ],
        ),
        _q(
            "mle_fe_003",
            r,
            "feature_engineering",
            "hard",
            "What causes training-serving skew in production ML features, and how does a unified feature store or shared transformation code prevent it?",
            "Training-serving skew arises when offline batch SQL/Pandas code used during training differs subtly from online real-time feature computation—due to mismatched null handling, stale aggregates, time-window bugs, or library discrepancies. A feature store (offline + online sync) or shared single-source transformation module ensures identical feature definitions power both training snapshots and low-latency inference.",
            [
                ("Training-serving skew occurs when online inference features diverge from offline training feature logic or distributions", 1.75, True),
                ("Common culprits include duplicated transformation code, timestamp misalignment, and library mismatches", 1.25, True),
                ("Unified feature stores or shared transformation libraries keep offline training and online serving features consistent", 1.5, True),
            ],
        ),
        # 4. model_training
        _q(
            "mle_train_001",
            r,
            "model_training",
            "easy",
            "Why do ML pipelines separate training, validation, and test splits, and why is fixing random seeds alone sometimes insufficient for full reproducibility?",
            "The training set fits model parameters, the validation set tunes hyperparameters and prevents overfitting choices, and the untouched test set measures final unbiased generalization. Fixing random seeds helps, yet non-deterministic GPU kernels, floating-point atomic reductions, multi-worker data loading order, and floating software versions can still cause minor run-to-run drift.",
            [
                ("Training fits parameters, validation guides model/hyperparameter selection, and test remains an untouched final check", 1.5, True),
                ("Tuning repeatedly on the test set leaks performance feedback and invalidates generalization claims", 1.25, False),
                ("Non-deterministic GPU operations, parallel worker ordering, and library differences can break strict bitwise reproducibility despite fixed seeds", 1.5, True),
            ],
        ),
        _q(
            "mle_train_002",
            r,
            "model_training",
            "medium",
            "How do gradient accumulation and mixed-precision (FP16 or BF16) training help train larger deep models within limited GPU memory?",
            "Mixed-precision runs forward/backward passes primarily in 16-bit floats (FP16 with loss scaling or wider-range BF16) while keeping master FP32 weights, roughly halving activation VRAM and accelerating tensor-core math. Gradient accumulation simulates large effective batch sizes across multiple small micro-batches by summing gradients before stepping the optimizer, avoiding activation out-of-memory errors.",
            [
                ("Mixed precision uses 16-bit activations and weights to halve VRAM and speed matrix math while retaining FP32 stability", 1.5, True),
                ("Gradient accumulation sums gradients across micro-batches before updating weights to emulate larger batches within tight memory", 1.5, True),
                ("BF16 preserves FP32 exponent range so it typically avoids FP16 underflow loss scaling issues", 1.0, False),
            ],
        ),
        _q(
            "mle_train_003",
            r,
            "model_training",
            "hard",
            "Explain synchronous data-parallel distributed training across multiple GPUs, including gradient AllReduce and why batch size changes affect learning rates.",
            "In synchronous data parallelism (DDP), every GPU holds a full copy of model weights and processes a distinct data shard per step. After backward passes finish, GPUs run a ring or tree AllReduce collective to average gradients identically across replicas before applying identical optimizer updates. Scaling effective global batch size across GPUs reduces gradient noise, typically requiring proportional or square-root learning-rate scaling plus warmup.",
            [
                ("Each worker GPU replicates model weights and processes an independent mini-batch shard", 1.5, True),
                ("AllReduce averages gradients across GPUs synchronously so all replicas stay identical after updates", 1.5, True),
                ("Larger global effective batch sizes usually require learning rate scaling and warmup to maintain convergence stability", 1.5, True),
            ],
        ),
        # 5. model_evaluation
        _q(
            "mle_eval_001",
            r,
            "model_evaluation",
            "easy",
            "Why can an improvement in offline validation AUC or F1 fail to translate into better online business metrics after deployment?",
            "Offline datasets can suffer from stale distributions, training-serving skew, or feedback loops, and ranking metrics like AUC often ignore real-world latency budgets, user experience costs, or asymmetric false-positive business penalties. Online outcomes also depend on downstream decision thresholds, UX interactions, and system constraints invisible in offline test logs.",
            [
                ("Offline metrics optimize proxy classification or ranking loss rather than direct business revenue, trust, or latency costs", 1.5, True),
                ("Distribution shift, missing constraints, or stale offline snapshots break offline-to-online correlation", 1.5, True),
                ("Production latency limits or downstream product UX changes can offset pure offline accuracy gains", 1.25, False),
            ],
        ),
        _q(
            "mle_eval_002",
            r,
            "model_evaluation",
            "medium",
            "When does standard random k-fold cross-validation cause optimistic data leakage, and when should you enforce group or time-series splits instead?",
            "Random k-fold breaks when observations share underlying groups—like multiple answers to the same question, multiple scans per patient, or user sessions—allowing near-duplicates across train and test folds. Similarly, temporal forecasting data leaks future trends if shuffled randomly. Use GroupKFold to keep grouped entities strictly disjoint and expanding/rolling time splits so models only predict future intervals from past history.",
            [
                ("Random k-fold leaks correlated observations when multiple rows belong to the same user, patient, or question group", 1.5, True),
                ("Shuffling time-ordered data leaks future patterns into historical training folds", 1.5, True),
                ("Use GroupKFold for entity grouping and chronological rolling/expanding splits for temporal tasks", 1.5, True),
            ],
        ),
        _q(
            "mle_eval_003",
            r,
            "model_evaluation",
            "hard",
            "Compare shadow deployments, canary rollouts, and randomized A/B tests when safely shipping a new ML model to live production traffic.",
            "Shadow deployment mirrors live inputs to the new model asynchronously to log latency, errors, and output distributions with zero user impact, though it cannot capture user behavioral feedback. A canary rollout shifts a small live traffic slice gradually to detect crashes or SLA regressions early. A randomized A/B test splits comparable user traffic under statistical power rules to measure true causal impact on online business metrics.",
            [
                ("Shadow deployment evaluates real traffic silently in parallel without exposing predictions to users", 1.5, True),
                ("Canary rollouts limit blast radius by exposing a small traffic percentage first before full promotion", 1.25, True),
                ("Randomized A/B tests quantify causal online metric lift under controlled hypothesis testing", 1.5, True),
            ],
        ),
        # 6. deep_learning
        _q(
            "mle_dl_001",
            r,
            "deep_learning",
            "easy",
            "What do model.eval() and torch.no_grad() change in PyTorch, and what bugs occur if either is omitted during validation or serving?",
            "Calling model.eval() switches stochastic layers like Dropout off and instructs BatchNorm to use stored running statistics rather than current mini-batch variance—forgetting it causes noisy predictions or failure on batch size 1. Wrapping inference in torch.no_grad() disables autograd graph construction, avoiding severe memory bloat and wasted compute while leaving evaluation mode unaffected.",
            [
                ("model.eval() disables Dropout randomness and switches BatchNorm to stored running population statistics", 1.75, True),
                ("torch.no_grad() stops PyTorch from storing intermediate activations for gradient computation", 1.5, True),
                ("Omitting eval causes noisy inaccurate inference while omitting no_grad wastes VRAM and causes OOM errors", 1.25, True),
            ],
        ),
        _q(
            "mle_dl_002",
            r,
            "deep_learning",
            "medium",
            "Why are learning rate warmup and decoupled weight decay (such as AdamW) important when training modern deep learning models?",
            "At initialization, random weights and uncalibrated Adam second-moment estimates can cause huge erratic updates early on, so linear warmup eases step sizes cleanly until gradient statistics stabilize. Standard L2 regularization interacts poorly with adaptive Adam scaling, whereas AdamW decouples weight decay directly from gradient scaling so large parameters shrink consistently for better generalization.",
            [
                ("Learning rate warmup prevents large destabilizing early steps while adaptive optimizer statistics stabilize", 1.5, True),
                ("Decoupled weight decay in AdamW regularizes weights consistently without distortion from adaptive per-parameter scaling", 1.5, True),
                ("Together they stabilize deep Transformer and CNN optimization and improve generalization", 1.0, False),
            ],
        ),
        _q(
            "mle_dl_003",
            r,
            "deep_learning",
            "hard",
            "Suppose a deep neural network suddenly diverges to NaN loss mid-training; walk through the root causes and systematic debugging checks you would run.",
            "Sudden NaN losses usually stem from exploding gradients, excessive learning rates, FP16 numeric overflow, division-by-zero inside custom losses or normalization, or corrupted NaN/Inf input batches. Systematic checks verify clean finite inputs/labels first, inspect gradient norms with anomaly detection enabled, apply gradient clipping, lower the learning rate or enable warmup, and test FP32 or BF16 precision.",
            [
                ("Common culprits include exploding gradients, overly high learning rates, corrupted NaN inputs, or FP16 overflow", 1.5, True),
                ("First check data inputs, labels, and numerical edge cases like log(0) or division by zero in losses", 1.5, True),
                ("Stabilization fixes include gradient norm clipping, lowering learning rate, warmup, and switching to BF16 or FP32", 1.5, True),
            ],
        ),
        # 7. mlops
        _q(
            "mle_ops_001",
            r,
            "mlops",
            "easy",
            "What is the difference between experiment tracking and a model registry in an MLOps lifecycle?",
            "Experiment tracking logs parameters, code commits, dataset versions, loss curves, and evaluation metrics across dozens of exploratory runs to compare hypotheses. A model registry acts as a versioned governance catalog for approved candidate artifacts, tracking lineage, stage promotions (staging vs production), approval metadata, and rollback targets.",
            [
                ("Experiment tracking records hyperparameters, code versions, and metrics across trial runs for comparison", 1.5, True),
                ("A model registry versions production-candidate artifacts alongside lineage and deployment lifecycle stages", 1.5, True),
                ("Registries support governed promotion, auditing, and instant rollback in deployment pipelines", 1.25, False),
            ],
        ),
        _q(
            "mle_ops_002",
            r,
            "mlops",
            "medium",
            "Distinguish between data drift and concept drift in deployed ML systems, and explain how each is monitored when ground-truth labels arrive slowly.",
            "Data (covariate) drift occurs when the input feature distribution P(X) shifts away from training data—detectable immediately without labels using statistical tests like PSI, KS, or embedding distance. Concept drift occurs when the conditional relationship P(Y|X) changes so the same inputs now correspond to different outcomes, requiring delayed label joins, human audits, or proxy signals to diagnose.",
            [
                ("Data drift shifts input feature distributions P(X) and can be detected immediately using statistical tests without labels", 1.5, True),
                ("Concept drift changes the true input-to-target relationship P(Y|X) so model accuracy drops even on familiar inputs", 1.5, True),
                ("When labels are delayed, teams monitor prediction confidence drift, slice audits, and targeted human labeling", 1.25, True),
            ],
        ),
        _q(
            "mle_ops_003",
            r,
            "mlops",
            "hard",
            "How do you design safe automated retraining pipelines with validation gates so degraded models are never automatically promoted to production?",
            "Automated retraining triggers on schedule or confirmed drift, builds reproducible versioned training/evaluation splits, and tests the new model against the current champion on golden holdout slices, fairness/calibration checks, and latency/memory budgets. Only models beating explicit minimum acceptance gates advance to staging/canary evaluation rather than blindly overwriting production.",
            [
                ("Retraining pipelines enforce reproducible splits, versioned artifacts, and strict champion-challenger comparisons", 1.5, True),
                ("Multi-dimensional release gates check accuracy slices, calibration, bias, and inference latency/RAM limits", 1.5, True),
                ("Failing gates block promotion and alert engineers rather than silently degrading live predictions", 1.25, True),
            ],
        ),
        # 8. model_deployment
        _q(
            "mle_dep_001",
            r,
            "model_deployment",
            "easy",
            "Compare batch prediction pipelines with real-time synchronous API serving in latency constraints, infrastructure cost, and feature freshness.",
            "Batch inference scores millions of stored inputs on a schedule and caches results in a database, offering high throughput, lower cost, and decoupled latency at the expense of stale predictions when user context changes rapidly. Real-time APIs evaluate live requests over REST or gRPC in milliseconds using fresh contextual inputs, requiring always-on compute, autoscaling, and strict tail-latency guarantees.",
            [
                ("Batch inference precomputes scheduled predictions with high throughput and simpler scaling when slight staleness is acceptable", 1.5, True),
                ("Real-time serving computes low-latency predictions on live fresh request context via APIs", 1.5, True),
                ("Real-time services carry higher always-on operational complexity and tight tail-latency requirements", 1.25, False),
            ],
        ),
        _q(
            "mle_dep_002",
            r,
            "model_deployment",
            "medium",
            "What best practices keep an ML model's Docker serving image lean, secure, and reliable within tight container RAM budgets?",
            "Install CPU-only wheels when no GPU is attached to avoid gigabytes of unused CUDA libraries, use slim base images with multi-stage or cached builds, and pin dependencies cleanly. Run as a non-root user, verify artifact presence or hashes at startup, measure realistic peak RSS memory instead of assuming disk size equals RAM, and configure explicit health checks.",
            [
                ("Install CPU-only builds when GPUs are absent and use slim base images to avoid multi-gigabyte bloat", 1.5, True),
                ("Run containers as non-root with pinned dependencies and clear health-check probes", 1.25, True),
                ("Measure actual peak RSS memory under inference load so container RAM limits prevent OOM kills", 1.5, True),
            ],
        ),
        _q(
            "mle_dep_003",
            r,
            "model_deployment",
            "hard",
            "Why is p99 tail latency often more critical than mean latency for real-time ML services, and what causes latency spikes or cold starts?",
            "In microservice fan-outs or interactive UIs, user-facing reliability is bounded by the slowest percentile; even a fast mean hides p99 stalls that trip client timeouts and degrade experience. Spikes often come from cold starts loading multi-hundred-megabyte weights from disk or network, garbage collection pauses, variable input token lengths, or CPU thread contention across workers.",
            [
                ("Tail percentiles like p99 dominate user-perceived timeouts and cascading fan-out delays more than mean latency", 1.5, True),
                ("Cold starts occur when new replicas must initialize runtimes and load large model weights before serving", 1.5, True),
                ("Latency spikes also arise from input length variance, GC pauses, and CPU thread oversubscription", 1.25, True),
            ],
        ),
        # 9. data_pipelines
        _q(
            "mle_pipe_001",
            r,
            "data_pipelines",
            "easy",
            "Why should automated schema and data quality validation run before feature extraction and model training in ML pipelines?",
            "Upstream schema changes—like renamed columns, shifted data types, unexpected nulls, or out-of-range units—can silently pass into numerical pipelines, wasting expensive training compute or corrupting live model weights. Failing fast with explicit Pydantic or schema checks preserves data integrity and surfaces exact upstream faults immediately.",
            [
                ("Upstream data bugs like missing columns, null spikes, or type drift can silently corrupt training", 1.5, True),
                ("Validating schemas and value ranges early fails fast before wasting training compute or polluting model registries", 1.5, True),
                ("Clear validation errors simplify root-cause debugging across data producers and ML teams", 1.0, False),
            ],
        ),
        _q(
            "mle_pipe_002",
            r,
            "data_pipelines",
            "medium",
            "What makes a training or feature data pipeline idempotent, and why are point-in-time joins necessary to prevent future leakage?",
            "An idempotent pipeline yields identical clean outputs even if a failed job is retried or re-run over the same partition, avoiding duplicate rows or corrupted state. Point-in-time (as-of) joins match each training label strictly against feature values recorded before the prediction event timestamp, preventing future updates from leaking backward into historical training examples.",
            [
                ("Idempotent pipelines allow safe retries and backfills without duplicating rows or corrupting partitions", 1.5, True),
                ("Point-in-time joins retrieve only feature snapshots known at or before each event's decision timestamp", 1.75, True),
                ("Ignoring event timestamps in joins leaks future post-decision changes into training", 1.25, True),
            ],
        ),
        _q(
            "mle_pipe_003",
            r,
            "data_pipelines",
            "hard",
            "Compare streaming feature pipelines with batch ETL jobs, and explain how teams prevent divergence between historical batch features and real-time stream features.",
            "Batch ETL scans large historical partitions efficiently on schedules for offline training, while streaming pipelines (such as Kafka plus Flink) compute rolling window counters within seconds for live inference. To prevent logic drift between SQL batch jobs and streaming operators, teams define features declaratively once—executing shared logic across offline/online feature stores or unified Kappa/streaming-backfill pipelines and auditing parity continuously.",
            [
                ("Batch pipelines compute high-throughput historical snapshots while streaming pipelines maintain low-latency recent windows", 1.5, True),
                ("Maintaining separate batch and streaming codebases causes subtle feature drift between training and serving", 1.5, True),
                ("Teams align both via shared declarative feature definitions, unified backfillable streams, and parity checks", 1.5, True),
            ],
        ),
        # 10. ml_system_design
        _q(
            "mle_sys_001",
            r,
            "ml_system_design",
            "easy",
            "Before choosing a complex deep model for a new ML product feature, how do you frame the prediction target, baseline heuristic, and system constraints?",
            "Start from the concrete user decision and business metric, defining a clear observable prediction target, input availability at decision time, and acceptable latency/cost/privacy budgets. Build a simple rule heuristic or linear/tabular baseline first to validate data quality, label plumbing, and end-to-end infrastructure before investing in heavier ML architectures.",
            [
                ("Define the user decision, measurable prediction label, and product objective before modeling", 1.5, True),
                ("Establish latency, memory, privacy, and fallback constraints upfront", 1.25, True),
                ("Ship a simple heuristic or linear baseline first to verify end-to-end data and establish an honest benchmark", 1.5, True),
            ],
        ),
        _q(
            "mle_sys_002",
            r,
            "ml_system_design",
            "medium",
            "Why do large-scale recommendation or search systems split serving into candidate generation, feature hydration, and ranking stages?",
            "Scoring millions of items per query with rich cross-features and deep ranking models is far too slow for real-time SLAs. Candidate generation uses ultra-fast heuristics or bi-encoder ANN search to narrow millions down to hundreds, feature hydration fetches item/user context in bulk, and heavy ranking models plus business re-ranking score only that small shortlist within latency limits.",
            [
                ("Evaluating heavy models across millions of items per request violates real-time latency budgets", 1.5, True),
                ("Fast candidate retrieval narrows the universe to a few hundred relevant items using lightweight ANN or rules", 1.5, True),
                ("Heavy ranking models and business rules then compute accurate ordered scores over the hydrated shortlist", 1.5, True),
            ],
        ),
        _q(
            "mle_sys_003",
            r,
            "ml_system_design",
            "hard",
            "Explain how position bias and closed feedback loops distort training data in ranking or recommendation systems, and how engineers mitigate them.",
            "Users click top-ranked positions far more often regardless of true relevance (position bias), and models trained solely on historical served impressions reinforce what the previous system already exposed (closed feedback loop), starving unseen items. Mitigations include controlled random exploration traffic, inverse propensity weighting (IPW), logging exposure context separately, and position-aware debiasing features.",
            [
                ("Position bias skews clicks toward higher display slots independent of true item relevance", 1.5, True),
                ("Closed feedback loops bias training logs toward items the existing model chose to show", 1.5, True),
                ("Mitigations include logging propensities with IPW, controlled exploration traffic, and explicit position features", 1.5, True),
            ],
        ),
    ]


def _write_jsonl(path: Path, questions: list[Question]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [q.model_dump_json() for q in questions]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ds_path = ROOT / "data" / "processed" / "questions_ds_v2.jsonl"
    seen_texts: dict[str, str] = {}
    seen_ids: set[str] = set()
    if ds_path.exists():
        for raw in ds_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            q = Question.model_validate_json(raw)
            seen_ids.add(q.question_id)
            seen_texts[q.question_text.strip().lower()] = q.question_id

    outputs = [
        (ROOT / "data" / "processed" / "questions_sde_v1.jsonl", build_sde_questions()),
        (ROOT / "data" / "processed" / "questions_ai_v1.jsonl", build_ai_engineer_questions()),
        (ROOT / "data" / "processed" / "questions_mle_v1.jsonl", build_ml_engineer_questions()),
    ]

    for out_path, items in outputs:
        for q in items:
            if q.question_id in seen_ids:
                raise ValueError(f"Duplicate question_id across banks: {q.question_id}")
            norm_text = q.question_text.strip().lower()
            if norm_text in seen_texts:
                raise ValueError(
                    f"Duplicate question_text between {q.question_id} and {seen_texts[norm_text]}"
                )
            seen_ids.add(q.question_id)
            seen_texts[norm_text] = q.question_id
        _write_jsonl(out_path, items)
        print(f"Wrote {len(items)} validated questions -> {out_path.relative_to(ROOT)}")

    print(f"Total unique questions across all 4 roles: {len(seen_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
