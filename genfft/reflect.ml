(* A packed complex DFT of length 16.  Bind the shared values before
   scheduling so reassociation cannot undo the two reflections. *)
open Complex
let enabled = ref false
let option = "-reflect16", Arg.Set enabled, " use the Reflect 16-point SIMD DFT"

let schedule n sign input output =
  if n <> 16 then invalid_arg "-reflect16 requires -n 16";
  if not !Magic.enable_fma then invalid_arg "-reflect16 requires -fma";
  let code = ref [] in
  let emit v x = code := assign_real v x :: !code in
  let bind x =
    let v = Variable.make_temporary () in
    emit v x;
    make (Expr.Load v, Expr.Num Number.zero)
  in
  let a = Array.init n (fun k -> bind (input k)) in
  let store k x = emit (fst (output ((n + sign * k) mod n))) x in
  let rot x = nan Expr.I @* x in
  let scaled_i k x = k @* bind (rot x) in
  let h = inverse_int_sqrt 2 and r = int_sqrt 2 in
  let t = tan 16 1 and c = real (exp 16 1) in
  let u = one @+ t @* t and s = c @* cot 16 1 in
  let sum x y = bind (x @+ y) and diff x y = bind (x @- y) in
  let pair x y = sum x y, diff x y in
  (* Even samples. *)
  let a0, a1 = pair a.(0) a.(8) and a2, a3 = pair a.(4) a.(12) in
  let a4, a5 = pair a0 a2 in
  let a6 = diff a.(2) a.(10) and a7 = sum a.(14) a.(6) in
  let a8 = sum a6 a7 in
  let a9 = diff a8 (two @* a.(6)) and a10 = sum a8 (two @* a.(10)) in
  let a11 = diff a9 (two @* a6) and a12 = diff a10 (two @* a7) in
  let a13, a14 = pair a4 a10 in
  let a15 = diff a1 (h @* a9) and a16 = diff a3 (h @* a11) in
  (* Odd samples, in the two cyclic classes 4j+1 and 4j-1. *)
  let b0 = sum a.(1) a.(9) and b1 = diff a.(15) a.(7) in
  let b2 = sum b0 b1 in
  let b3 = diff b2 (two @* a.(15)) and b4 = diff b2 (two @* a.(9)) in
  let b5 = sum a.(5) a.(13) and b6 = diff a.(3) a.(11) in
  let b7 = sum b5 b6 in
  let b8 = sum b7 (two @* a.(11)) and b9 = diff b7 (two @* a.(13)) in
  let b10 = diff b3 b8 in
  let b11 = sum b10 (two @* b5) and b12 = diff b10 (two @* b0) in
  let b13 = diff b11 (two @* b3) and b14 = sum b12 (two @* b8) in
  store 0 (a13 @- b12); store 8 (a13 @+ b12);
  store 4 (a14 @+ rot b11); store 12 (a14 @- rot b11);
  (* The even rotations share e.  Express the corrections as packed
     complex operations rather than extracting individual lanes. *)
  let e = diff a15 (rot a16) in
  let e3 = diff e (scaled_i r a11) and e7 = sum e (r @* a9) in
  (* Reflect at pi/8.  Both differences use d; absorb 1/t into s. *)
  let p = diff b4 (t @* b9) in
  let p1 = sum p (two @* t @* b6) and q2 = diff p (two @* b1) in
  let d = sum p1 (scaled_i t q2) in
  let dp = sum d (scaled_i u b9) and dq = diff d (u @* b4) in
  let y = sum e7 (c @* dp) in
  let y7 = diff y (two @* c @* p1) and y1 = sum y (scaled_i two a16) in
  store 7 y7; store 1 y1;
  store 15 ((two @* e7) @- y7); store 9 (y1 @- two @* c @* dp);
  let z = diff e3 (s @* dq) in
  let y3 = sum z (scaled_i (two @* c) q2) and y5 = diff (two @* a15) z in
  store 3 y3; store 5 y5;
  store 11 ((two @* e3) @- y3); store 13 (y5 @- two @* s @* dq);
  let g = diff a5 (rot a12) and j = sum b14 (rot b13) in
  let k = diff g (h @* j) in
  let y14 = sum k (scaled_i r b13) and y2 = sum k (scaled_i two a12) in
  store 14 y14; store 2 y2;
  store 6 ((two @* g) @- y14); store 10 (y2 @+ r @* j);
  Schedule.schedule (List.rev !code)
