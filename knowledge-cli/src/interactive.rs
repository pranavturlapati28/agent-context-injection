use std::io::{self, Write};

/// `Ok(None)` means stdin closed (EOF) — the caller should stop asking,
/// not treat it as an empty answer.
pub fn prompt(msg: &str) -> io::Result<Option<String>> {
    print!("{msg}");
    io::stdout().flush()?;
    let mut line = String::new();
    if io::stdin().read_line(&mut line)? == 0 {
        return Ok(None);
    }
    Ok(Some(line.trim().to_string()))
}

/// Like `prompt`, but an empty answer returns `default` instead of `""`.
pub fn prompt_default(msg: &str, default: &str) -> io::Result<Option<String>> {
    Ok(prompt(msg)?.map(|s| if s.is_empty() { default.to_string() } else { s }))
}

/// `y`/`yes`/`n`/`no` (case-insensitive); empty input takes `default_yes`.
/// Reprompts on anything else. `Ok(None)` only on stdin EOF.
pub fn prompt_yes_no(msg: &str, default_yes: bool) -> io::Result<Option<bool>> {
    loop {
        let Some(answer) = prompt(msg)? else { return Ok(None) };
        match answer.to_lowercase().as_str() {
            "" => return Ok(Some(default_yes)),
            "y" | "yes" => return Ok(Some(true)),
            "n" | "no" => return Ok(Some(false)),
            _ => println!("Please answer y or n."),
        }
    }
}
