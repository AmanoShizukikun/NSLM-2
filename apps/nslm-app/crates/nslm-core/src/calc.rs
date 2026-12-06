use std::num::IntErrorKind;

const MAX_LEN: usize = 80;
const MAX_INT: i128 = 1_000_000_000_000_000;
const MAX_FLOAT: f64 = 1e15;
const MAX_EXP: u128 = 64;
const MAX_EXP_F: f64 = 64.0;

const ERR_LEN: &str = "錯誤：算式太長或是空的";
const ERR_SYNTAX: &str = "錯誤：看不懂這個算式";
const ERR_DISALLOWED: &str = "錯誤：不允許的算式";
const ERR_DIV_ZERO: &str = "錯誤：不能除以 0";
const ERR_TOO_LARGE: &str = "錯誤：結果太大";

#[derive(Clone, Copy, Debug)]
enum Num {
    Int(i128),
    Float(f64),
}

impl Num {
    fn as_f64(self) -> f64 {
        match self {
            Num::Int(n) => n as f64,
            Num::Float(f) => f,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CalcError {
    Syntax,
    Disallowed,
    DivZero,
    TooLarge,
}

impl CalcError {
    fn msg(self) -> &'static str {
        match self {
            CalcError::Syntax => ERR_SYNTAX,
            CalcError::Disallowed => ERR_DISALLOWED,
            CalcError::DivZero => ERR_DIV_ZERO,
            CalcError::TooLarge => ERR_TOO_LARGE,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Token {
    Num(Num),
    TooLargeNum,
    Plus,
    Minus,
    Star,
    Slash,
    FloorDiv,
    Percent,
    Pow,
    LParen,
    RParen,
    Ident,
    Str,
}

#[derive(Clone, Copy, Debug)]
enum UnOp {
    Pos,
    Neg,
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
}

#[derive(Debug)]
enum Expr {
    Num(Num),
    TooLargeNum,
    Disallowed,
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
}

fn normalize(expr: &str) -> String {
    let mut out = String::with_capacity(expr.len());
    for ch in expr.chars() {
        match ch {
            '×' | '＊' => out.push('*'),
            '÷' | '／' => out.push('/'),
            '＋' => out.push('+'),
            '－' | '−' => out.push('-'),
            '（' => out.push('('),
            '）' => out.push(')'),
            '％' => out.push('%'),
            '，' | ',' | '＝' | '=' | ' ' | '\u{3000}' => {}
            '^' => out.push_str("**"),
            '０'..='９' => out.push(char::from(b'0' + (ch as u32 - '０' as u32) as u8)),
            '．' => out.push('.'),
            other => out.push(other),
        }
    }
    out
}

fn read_digits(bytes: &[u8], pos: &mut usize, buf: &mut String) -> Result<usize, CalcError> {
    let mut count = 0usize;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b.is_ascii_digit() {
            buf.push(char::from(b));
            *pos += 1;
            count += 1;
        } else if b == b'_' {
            if count == 0 || *pos + 1 >= bytes.len() || !bytes[*pos + 1].is_ascii_digit() {
                return Err(CalcError::Syntax);
            }
            *pos += 1;
        } else {
            break;
        }
    }
    Ok(count)
}

fn read_exponent(bytes: &[u8], pos: &mut usize, buf: &mut String) -> Result<bool, CalcError> {
    if *pos >= bytes.len() || !matches!(bytes[*pos], b'e' | b'E') {
        return Ok(false);
    }
    buf.push('e');
    *pos += 1;
    if *pos < bytes.len() && matches!(bytes[*pos], b'+' | b'-') {
        buf.push(char::from(bytes[*pos]));
        *pos += 1;
    }
    if read_digits(bytes, pos, buf)? == 0 {
        return Err(CalcError::Syntax);
    }
    Ok(true)
}

fn lex_number(bytes: &[u8], pos: &mut usize) -> Result<Token, CalcError> {
    let mut buf = String::new();
    let mut is_float = false;
    if bytes[*pos] == b'.' {
        if *pos + 1 >= bytes.len() || !bytes[*pos + 1].is_ascii_digit() {
            return Err(CalcError::Syntax);
        }
        is_float = true;
        buf.push_str("0.");
        *pos += 1;
        read_digits(bytes, pos, &mut buf)?;
        read_exponent(bytes, pos, &mut buf)?;
    } else {
        read_digits(bytes, pos, &mut buf)?;
        if *pos < bytes.len() && bytes[*pos] == b'.' {
            is_float = true;
            buf.push('.');
            *pos += 1;
            if *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                read_digits(bytes, pos, &mut buf)?;
            } else if *pos < bytes.len() && bytes[*pos] == b'_' {
                return Err(CalcError::Syntax);
            }
        }
        if read_exponent(bytes, pos, &mut buf)? {
            is_float = true;
        }
    }

    if is_float {
        buf.parse::<f64>().map(|f| Token::Num(Num::Float(f))).map_err(|_| CalcError::Syntax)
    } else {
        if buf.len() > 1 && buf.starts_with('0') && buf.bytes().any(|b| b != b'0') {
            return Err(CalcError::Syntax);
        }
        match buf.parse::<i128>() {
            Ok(n) => Ok(Token::Num(Num::Int(n))),
            Err(e) if matches!(e.kind(), IntErrorKind::PosOverflow | IntErrorKind::NegOverflow) => Ok(Token::TooLargeNum),
            Err(_) => Err(CalcError::Syntax),
        }
    }
}

fn tokenize(s: &str) -> Result<Vec<Token>, CalcError> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut tokens = Vec::new();
    while pos < bytes.len() {
        let b = bytes[pos];
        match b {
            b'\t' | b'\r' | b'\n' => pos += 1,
            b'0'..=b'9' | b'.' => tokens.push(lex_number(bytes, &mut pos)?),
            b'+' => {
                tokens.push(Token::Plus);
                pos += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                pos += 1;
            }
            b'*' => {
                if pos + 1 < bytes.len() && bytes[pos + 1] == b'*' {
                    tokens.push(Token::Pow);
                    pos += 2;
                } else {
                    tokens.push(Token::Star);
                    pos += 1;
                }
            }
            b'/' => {
                if pos + 1 < bytes.len() && bytes[pos + 1] == b'/' {
                    tokens.push(Token::FloorDiv);
                    pos += 2;
                } else {
                    tokens.push(Token::Slash);
                    pos += 1;
                }
            }
            b'%' => {
                tokens.push(Token::Percent);
                pos += 1;
            }
            b'(' => {
                tokens.push(Token::LParen);
                pos += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                pos += 1;
            }
            b'\'' | b'"' => {
                let quote = b;
                pos += 1;
                let mut closed = false;
                while pos < bytes.len() {
                    let cur = bytes[pos];
                    if cur == b'\\' {
                        pos += 1;
                        let ch = s[pos..].chars().next().ok_or(CalcError::Syntax)?;
                        pos += ch.len_utf8();
                    } else if cur == quote {
                        pos += 1;
                        closed = true;
                        break;
                    } else if cur == b'\n' || cur == b'\r' {
                        return Err(CalcError::Syntax);
                    } else if cur < 128 {
                        pos += 1;
                    } else {
                        let ch = s[pos..].chars().next().ok_or(CalcError::Syntax)?;
                        pos += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(CalcError::Syntax);
                }
                tokens.push(Token::Str);
            }
            _ => {
                let ch = s[pos..].chars().next().ok_or(CalcError::Syntax)?;
                if ch == '_' || ch.is_alphabetic() {
                    pos += ch.len_utf8();
                    while pos < s.len() {
                        let Some(c) = s[pos..].chars().next() else { break };
                        if c == '_' || c.is_alphanumeric() {
                            pos += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    tokens.push(Token::Ident);
                } else {
                    return Err(CalcError::Syntax);
                }
            }
        }
    }
    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<Token> {
        self.tokens.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<Token> {
        let t = self.peek()?;
        self.pos += 1;
        Some(t)
    }

    fn parse_expr(&mut self) -> Result<Expr, CalcError> {
        let e = self.parse_add()?;
        if self.pos != self.tokens.len() {
            return Err(CalcError::Syntax);
        }
        Ok(e)
    }

    fn parse_add(&mut self) -> Result<Expr, CalcError> {
        let mut left = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Token::Plus) => Some(BinOp::Add),
            Some(Token::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.bump();
            let right = self.parse_mul()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr, CalcError> {
        let mut left = self.parse_unary()?;
        while let Some(op) = match self.peek() {
            Some(Token::Star) => Some(BinOp::Mul),
            Some(Token::Slash) => Some(BinOp::Div),
            Some(Token::FloorDiv) => Some(BinOp::FloorDiv),
            Some(Token::Percent) => Some(BinOp::Mod),
            _ => None,
        } {
            self.bump();
            let right = self.parse_unary()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, CalcError> {
        match self.peek() {
            Some(Token::Plus) => {
                self.bump();
                Ok(Expr::Unary(UnOp::Pos, Box::new(self.parse_unary()?)))
            }
            Some(Token::Minus) => {
                self.bump();
                Ok(Expr::Unary(UnOp::Neg, Box::new(self.parse_unary()?)))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr, CalcError> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Pow)) {
            self.bump();
            let exp = self.parse_unary()?;
            return Ok(Expr::Binary(BinOp::Pow, Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<Expr, CalcError> {
        match self.bump() {
            Some(Token::Num(n)) => Ok(Expr::Num(n)),
            Some(Token::TooLargeNum) => Ok(Expr::TooLargeNum),
            Some(Token::Str) => Ok(Expr::Disallowed),
            Some(Token::Ident) => {
                while matches!(self.peek(), Some(Token::LParen)) {
                    self.bump();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        let _ = self.parse_add()?;
                    }
                    if !matches!(self.bump(), Some(Token::RParen)) {
                        return Err(CalcError::Syntax);
                    }
                }
                Ok(Expr::Disallowed)
            }
            Some(Token::LParen) => {
                if matches!(self.peek(), Some(Token::RParen)) {
                    self.bump();
                    return Ok(Expr::Disallowed);
                }
                let inner = self.parse_add()?;
                if !matches!(self.bump(), Some(Token::RParen)) {
                    return Err(CalcError::Syntax);
                }
                Ok(inner)
            }
            _ => Err(CalcError::Syntax),
        }
    }
}

fn float_divmod(x: f64, y: f64) -> (f64, f64) {
    let mut m = x % y;
    let mut div = (x - m) / y;
    if m != 0.0 {
        if (y < 0.0) != (m < 0.0) {
            m += y;
            div -= 1.0;
        }
    } else {
        m = 0.0_f64.copysign(y);
    }
    let floordiv = if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 {
            f += 1.0;
        }
        f
    } else {
        0.0_f64.copysign(x / y)
    };
    (floordiv, m)
}

fn eval(expr: &Expr) -> Result<Num, CalcError> {
    match expr {
        Expr::Num(n) => Ok(*n),
        Expr::TooLargeNum => Err(CalcError::TooLarge),
        Expr::Disallowed => Err(CalcError::Disallowed),
        Expr::Unary(op, inner) => {
            let v = eval(inner)?;
            match (op, v) {
                (UnOp::Pos, v) => Ok(v),
                (UnOp::Neg, Num::Int(n)) => n.checked_neg().map(Num::Int).ok_or(CalcError::TooLarge),
                (UnOp::Neg, Num::Float(f)) => Ok(Num::Float(-f)),
            }
        }
        Expr::Binary(op, lhs, rhs) => {
            let a = eval(lhs)?;
            let b = eval(rhs)?;
            match op {
                BinOp::Add => match (a, b) {
                    (Num::Int(x), Num::Int(y)) => x.checked_add(y).map(Num::Int).ok_or(CalcError::TooLarge),
                    _ => Ok(Num::Float(a.as_f64() + b.as_f64())),
                },
                BinOp::Sub => match (a, b) {
                    (Num::Int(x), Num::Int(y)) => x.checked_sub(y).map(Num::Int).ok_or(CalcError::TooLarge),
                    _ => Ok(Num::Float(a.as_f64() - b.as_f64())),
                },
                BinOp::Mul => match (a, b) {
                    (Num::Int(x), Num::Int(y)) => x.checked_mul(y).map(Num::Int).ok_or(CalcError::TooLarge),
                    _ => Ok(Num::Float(a.as_f64() * b.as_f64())),
                },
                BinOp::Div => {
                    let bf = b.as_f64();
                    if bf == 0.0 {
                        return Err(CalcError::DivZero);
                    }
                    Ok(Num::Float(a.as_f64() / bf))
                }
                BinOp::FloorDiv => match (a, b) {
                    (Num::Int(x), Num::Int(y)) => {
                        if y == 0 {
                            return Err(CalcError::DivZero);
                        }
                        let q = x.checked_div(y).ok_or(CalcError::TooLarge)?;
                        let r = x % y;
                        if r != 0 && (r < 0) != (y < 0) {
                            q.checked_sub(1).map(Num::Int).ok_or(CalcError::TooLarge)
                        } else {
                            Ok(Num::Int(q))
                        }
                    }
                    _ => {
                        let bf = b.as_f64();
                        if bf == 0.0 {
                            return Err(CalcError::DivZero);
                        }
                        Ok(Num::Float(float_divmod(a.as_f64(), bf).0))
                    }
                },
                BinOp::Mod => match (a, b) {
                    (Num::Int(x), Num::Int(y)) => {
                        if y == 0 {
                            return Err(CalcError::DivZero);
                        }
                        if y == -1 {
                            return Ok(Num::Int(0));
                        }
                        let mut r = x % y;
                        if r != 0 && (r < 0) != (y < 0) {
                            r += y;
                        }
                        Ok(Num::Int(r))
                    }
                    _ => {
                        let bf = b.as_f64();
                        if bf == 0.0 {
                            return Err(CalcError::DivZero);
                        }
                        Ok(Num::Float(float_divmod(a.as_f64(), bf).1))
                    }
                },
                BinOp::Pow => {
                    match b {
                        Num::Int(e) if e.unsigned_abs() > MAX_EXP => return Err(CalcError::Disallowed),
                        Num::Float(e) if e.abs() > MAX_EXP_F => return Err(CalcError::Disallowed),
                        _ => {}
                    }
                    match (a, b) {
                        (Num::Int(base), Num::Int(exp)) => {
                            if exp >= 0 {
                                base.checked_pow(exp as u32).map(Num::Int).ok_or(CalcError::TooLarge)
                            } else {
                                if base == 0 {
                                    return Err(CalcError::DivZero);
                                }
                                Ok(Num::Float((base as f64).powi(exp as i32)))
                            }
                        }
                        _ => {
                            let (af, bf) = (a.as_f64(), b.as_f64());
                            if af == 0.0 && bf < 0.0 {
                                return Err(CalcError::DivZero);
                            }
                            if af < 0.0 && bf.is_finite() && bf.fract() != 0.0 {
                                return Err(CalcError::Disallowed);
                            }
                            let res = if bf.is_finite() && bf.fract() == 0.0 {
                                af.powi(bf as i32)
                            } else {
                                af.powf(bf)
                            };
                            if af.is_finite() && bf.is_finite() && res.is_infinite() {
                                return Err(CalcError::Disallowed);
                            }
                            Ok(Num::Float(res))
                        }
                    }
                }
            }
        }
    }
}

fn eval_str(s: &str) -> Result<Num, CalcError> {
    let tokens = tokenize(s)?;
    if tokens.is_empty() {
        return Err(CalcError::Syntax);
    }
    let mut parser = Parser { tokens: &tokens, pos: 0 };
    let ast = parser.parse_expr()?;
    eval(&ast)
}

pub fn calc(expr: &str) -> String {
    let s = normalize(&crate::numerals::spoken_to_symbols(expr));
    if s.is_empty() || s.chars().count() > MAX_LEN {
        return ERR_LEN.into();
    }
    let val = match eval_str(&s) {
        Ok(v) => v,
        Err(e) => return e.msg().into(),
    };
    match val {
        Num::Float(v) => {
            if v.is_nan() || v.is_infinite() || v.abs() > MAX_FLOAT {
                return ERR_TOO_LARGE.into();
            }
            let raw = format!("{v:.6}");
            let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
            let text = if trimmed.is_empty() || trimmed == "-0" { "0" } else { trimmed };
            format!("{} = {text}", expr.trim())
        }
        Num::Int(v) => {
            if v.unsigned_abs() > MAX_INT as u128 {
                return ERR_TOO_LARGE.into();
            }
            format!("{} = {v}", expr.trim())
        }
    }
}
