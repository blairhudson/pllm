use super::{vector, Driver, Error, Program};
use pllm_garble::shared_rescale_reference::Context;
use zeroize::Zeroizing;

/// Final client-only additive token shares. No intermediate retrieval API.
pub struct TokenShares {
    values: Zeroizing<Vec<u64>>,
    validity: Zeroizing<Option<u64>>,
    program: [u8; 32],
    role: u8,
}

impl TokenShares {
    pub fn values(&self) -> &[u64] {
        &self.values
    }

    pub fn program_digest(&self) -> [u8; 32] {
        self.program
    }

    pub fn role(&self) -> u8 {
        self.role
    }

    pub fn validity_share(&self) -> Option<u64> {
        *self.validity
    }
}

/// Consuming one-role execution. Initial input has exactly the public initial
/// length, canonical A50 shares of client-validated IDs in [0,vocabulary). The
/// program owns public masks; private padding/length inputs are not supported.
pub struct Worker<'p> {
    program: &'p Program,
    role: u8,
    context: Context,
    input: Zeroizing<Vec<u64>>,
}

impl<'p> Worker<'p> {
    pub fn new(
        program: &'p Program,
        role: u8,
        context: Context,
        input: Zeroizing<Vec<u64>>,
    ) -> Result<Self, Error> {
        program.validate_role_input(context, role, &input)?;
        if input.capacity() > Program::MAX_ROLE_INPUT_CAPACITY_WORDS {
            return Err(Error::Resource);
        }
        // A deserializer may over-allocate. The compiler's charged gather
        // workspace covers copying into a canonical, erasing owner.
        let input = if input.capacity() == input.len() {
            input
        } else {
            let mut canonical = Zeroizing::new(vector(input.len())?);
            canonical.extend_from_slice(&input);
            canonical
        };
        Ok(Self {
            program,
            role,
            context,
            input,
        })
    }

    pub fn execute(self, driver: &mut impl Driver) -> Result<TokenShares, Error> {
        let (values, validity) =
            self.program
                .drive_role(self.context, self.role, &self.input, driver)?;
        Ok(TokenShares {
            values,
            validity,
            program: self.program.digest(),
            role: self.role,
        })
    }
}
