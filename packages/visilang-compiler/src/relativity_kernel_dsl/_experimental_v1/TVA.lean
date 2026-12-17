import Std

namespace TVA

inductive Polarity where
  | opposed | unknown | aligned
  deriving Repr, DecidableEq, BEq

structure Edge where
  id : Nat
  source : Nat
  eligible : Bool
  polarity : Polarity
  value : Int
  deriving Repr, DecidableEq, BEq

structure Program where
  destination : Nat
  edges : List Edge
  deriving Repr, DecidableEq, BEq

structure Summary where
  total : Int
  count : Nat
  deriving Repr, DecidableEq, BEq

def zero : Summary := ⟨0, 0⟩

def combine (a b : Summary) : Summary :=
  ⟨a.total + b.total, a.count + b.count⟩

theorem combine_assoc (a b c : Summary) :
    combine (combine a b) c = combine a (combine b c) := by
  cases a; cases b; cases c
  simp [combine, Int.add_assoc, Nat.add_assoc]

@[simp] theorem combine_zero_left (a : Summary) : combine zero a = a := by
  cases a
  simp [combine, zero]

@[simp] theorem combine_zero_right (a : Summary) : combine a zero = a := by
  cases a
  simp [combine, zero]

def contribution (e : Edge) : Summary :=
  if e.eligible then
    match e.polarity with
    | .opposed => ⟨-e.value, 1⟩
    | .unknown => zero
    | .aligned => ⟨e.value, 1⟩
  else zero

theorem unknown_contribution (e : Edge) (h : e.polarity = .unknown) :
    contribution e = zero := by
  simp [contribution, h]

theorem ineligible_contribution (e : Edge) (h : e.eligible = false) :
    contribution e = zero := by
  simp [contribution, h]

def aggregate : List Edge → Summary
  | [] => zero
  | e :: es => combine (contribution e) (aggregate es)

theorem aggregate_append (xs ys : List Edge) :
    aggregate (xs ++ ys) = combine (aggregate xs) (aggregate ys) := by
  induction xs with
  | nil => simp [aggregate]
  | cons e es ih => simp [aggregate, ih, combine_assoc]

theorem unknown_insert (before after : List Edge) (e : Edge)
    (h : e.polarity = .unknown) :
    aggregate (before ++ e :: after) = aggregate (before ++ after) := by
  simp [aggregate_append, aggregate, unknown_contribution e h]

/-- Exact rational representation, with a nonzero denominator. This is not Int.div. -/
def normalize (s : Summary) : Int × Nat := (s.total, max s.count 1)

def hasEvidence (s : Summary) : Bool := decide (s.count > 0)

theorem normalization_denominator_positive (s : Summary) :
    0 < (normalize s).2 := by
  simp only [normalize]
  omega

theorem unknown_insert_normalization (before after : List Edge) (e : Edge)
    (h : e.polarity = .unknown) :
    normalize (aggregate (before ++ e :: after)) =
      normalize (aggregate (before ++ after)) := by
  rw [unknown_insert before after e h]

theorem unknown_insert_validity (before after : List Edge) (e : Edge)
    (h : e.polarity = .unknown) :
    hasEvidence (aggregate (before ++ e :: after)) =
      hasEvidence (aggregate (before ++ after)) := by
  rw [unknown_insert before after e h]

theorem normalize_combined (xs ys : List Edge) :
    normalize (aggregate (xs ++ ys)) =
      ((aggregate xs).total + (aggregate ys).total,
       max ((aggregate xs).count + (aggregate ys).count) 1) := by
  rw [aggregate_append]
  rfl

/-- Tail-recursive executable evaluation, proved equal to the recursive model. -/
def aggregateAcc (acc : Summary) : List Edge → Summary
  | [] => acc
  | e :: es => aggregateAcc (combine acc (contribution e)) es

theorem aggregateAcc_eq (acc : Summary) (es : List Edge) :
    aggregateAcc acc es = combine acc (aggregate es) := by
  induction es generalizing acc with
  | nil => simp [aggregateAcc, aggregate]
  | cons e es ih => simp [aggregateAcc, aggregate, ih, combine_assoc]

def aggregateFast (es : List Edge) : Summary := aggregateAcc zero es

theorem aggregateFast_eq (es : List Edge) : aggregateFast es = aggregate es := by
  simp [aggregateFast, aggregateAcc_eq]

theorem partition_summary (es : List Edge) (n : Nat) :
    combine (aggregateFast (es.take n)) (aggregateFast (es.drop n)) =
      aggregateFast es := by
  rw [aggregateFast_eq, aggregateFast_eq, aggregateFast_eq, ← aggregate_append]
  simp

/-- Typed glyph alphabets are deliberately distinct from transport polarity and Bool. -/
inductive PolarityGlyph where
  | «⊖» | «?» | «⊕»
  deriving Repr, DecidableEq, BEq

inductive EligibilityGlyph where
  | «✓» | «×»
  deriving Repr, DecidableEq, BEq

def encodePolarity : Polarity → PolarityGlyph
  | .opposed => .«⊖»
  | .unknown => .«?»
  | .aligned => .«⊕»

def decodePolarity : PolarityGlyph → Polarity
  | .«⊖» => .opposed
  | .«?» => .unknown
  | .«⊕» => .aligned

def encodeEligibility : Bool → EligibilityGlyph
  | true => .«✓»
  | false => .«×»

def decodeEligibility : EligibilityGlyph → Bool
  | .«✓» => true
  | .«×» => false

structure EdgeToken where
  id : Nat
  source : Nat
  eligibility : EligibilityGlyph
  polarity : PolarityGlyph
  value : Int
  deriving Repr, DecidableEq, BEq

inductive Profile where
  | tvaMessageV1
  deriving Repr, DecidableEq, BEq

structure TokenDocument where
  schema : Profile
  destination : Nat
  edges : List EdgeToken
  deriving Repr, DecidableEq, BEq

def encodeEdge (e : Edge) : EdgeToken :=
  ⟨e.id, e.source, encodeEligibility e.eligible, encodePolarity e.polarity, e.value⟩

def decodeEdge (e : EdgeToken) : Edge :=
  ⟨e.id, e.source, decodeEligibility e.eligibility, decodePolarity e.polarity, e.value⟩

theorem edge_roundtrip (e : Edge) : decodeEdge (encodeEdge e) = e := by
  cases e with
  | mk id source eligible polarity value =>
    cases eligible <;> cases polarity <;> rfl

def encode (p : Program) : TokenDocument :=
  ⟨.tvaMessageV1, p.destination, p.edges.map encodeEdge⟩

def decode (d : TokenDocument) : Program :=
  ⟨d.destination, d.edges.map decodeEdge⟩

theorem program_roundtrip (p : Program) : decode (encode p) = p := by
  cases p with
  | mk destination edges =>
    simp [decode, encode, List.map_map, Function.comp_def, edge_roundtrip]

end TVA

#print axioms TVA.unknown_contribution
#print axioms TVA.unknown_insert
#print axioms TVA.unknown_insert_normalization
#print axioms TVA.unknown_insert_validity
#print axioms TVA.aggregate_append
#print axioms TVA.normalize_combined
#print axioms TVA.aggregateFast_eq
#print axioms TVA.partition_summary
#print axioms TVA.program_roundtrip
