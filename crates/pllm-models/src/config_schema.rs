// Private item emitter. The schema set lives at its parent invocation site;
// this engine has no model-family branches or default value implementations.

/// Private-engine fixtures use the same source include in positive and negative
/// doctests. Inclusion grants no public macro API or execution qualification.
///
/// Known named default (positive engine-access counterpart):
/// ```
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// fn label() -> String { String::new() }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults { label => "label": Text = existing(""); }
///     fields { value: named(label); } }
/// EMIT!();
/// # fn main() {
/// let _: Fixture = serde_json::from_str("{}").unwrap();
/// # }
/// ```
/// Unknown named default:
/// ```compile_fail
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults {} fields { value: named(missing); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// One default declaration (positive counterpart):
/// ```
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// fn label() -> String { String::new() }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults { label => "label": Text = existing(""); }
///     fields { value: named(label); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// Duplicate default name:
/// ```compile_fail,E0428
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// fn label() -> String { String::new() }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults { label => "label": Text = existing(""); label => "label": Text = existing(""); }
///     fields { value: named(label); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// Separate parent emitter names (positive counterpart):
/// ```
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// config_schema! { $;
///     emit FIRST; derives config; struct First; field_ids FirstField;
///     defaults {} fields { value: required(U64); }
///     emit SECOND; derives config; struct Second; field_ids SecondField;
///     defaults {} fields { value: required(U64); } }
/// FIRST!(); SECOND!();
/// # fn main() {
/// # }
/// ```
/// Duplicate parent emitter name:
/// ```compile_fail,E0428
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// config_schema! { $;
///     emit EMIT; derives config; struct First; field_ids FirstField;
///     defaults {} fields { value: required(U64); }
///     emit EMIT; derives config; struct Second; field_ids SecondField;
///     defaults {} fields { value: required(U64); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// Matching identifier/path (positive counterpart):
/// ```
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// fn label() -> String { String::new() }
/// fn other() -> String { String::new() }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults { label => "label": Text = existing(""); }
///     fields { value: named(label); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// Mismatched path, with BOTH functions available (not a missing-function test):
/// ```compile_fail,E0080
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// fn label() -> String { String::new() }
/// fn other() -> String { String::new() }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults { label => "other": Text = existing(""); }
///     fields { value: named(label); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// Supported optional policy (positive counterpart):
/// ```
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults {} fields { value: optional(U64, implicit, keep); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// Unsupported optional kind:
/// ```compile_fail
/// # use serde::{Deserialize, Serialize};
/// # include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_schema.rs"));
/// # mod config_census { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/config_census.rs")); }
/// config_schema! { $; emit EMIT; derives config; struct Fixture; field_ids Field;
///     defaults {} fields { value: optional(Text, implicit, keep); } }
/// EMIT!();
/// # fn main() {
/// # }
/// ```
/// Existing public field access and types (external-crate visibility):
/// ```
/// fn fields(c: &pllm_models::QwenConfig) {
///     let _: &String = &c.model_type;
///     let _: &u64 = &c.hidden_size;
///     let _: &u64 = &c.intermediate_size;
///     let _: &u32 = &c.num_hidden_layers;
///     let _: &u32 = &c.num_attention_heads;
///     let _: &u32 = &c.num_key_value_heads;
///     let _: &u64 = &c.vocab_size;
///     let _: &u64 = &c.max_position_embeddings;
///     let _: &String = &c.hidden_act;
///     let _: &String = &c.rms_norm_eps;
///     let _: &u64 = &c.rope_theta;
///     let _: &bool = &c.tie_word_embeddings;
///     let _: &Option<u64> = &c.sliding_window;
///     let _: &Option<bool> = &c.use_sliding_window;
/// }
/// ```
macro_rules! config_schema {
    ($d:tt; $($entries:tt)*) => {
        config_schema! { @next $d; $($entries)* }
    };
    (@next $d:tt;) => {};
    (@next $d:tt;
        emit $e:ident; derives $derive:ident; struct $v:vis $s:ident;
        field_ids $f:ident;
        defaults { $($default:ident => $path:literal : $kind:ident = existing($borrowed:expr);)* }
        fields { $($fields:tt)* }
        $($entries:tt)*
    ) => {
        // Parent-scope marker: macro shadowing cannot hide duplicate emitters.
        const $e: () = ();
        const _: () = $e;
        $(config_schema! { @default_kind $kind })*
        const _: () = {
            $(
                #[allow(non_upper_case_globals)]
                const $default: () = ();
                let () = $default;
                {
                    let name = stringify!($default).as_bytes();
                    let path = $path.as_bytes();
                    assert!(name.len() == path.len());
                    let mut i = 0;
                    while i < name.len() {
                        assert!(name[i] == path[i]);
                        i += 1;
                    }
                }
            )*
        };
        // Lookup uses the struct identifier in the separate macro namespace.
        // The resolved zero-argument emitter retains its own identifier $e.
        macro_rules! $s {
            $(
                (@lookup $default; $d($d rest:tt)*) => {
                    config_schema! { @named $kind $default $path ($borrowed) $d($d rest)* }
                };
            )*
            (@lookup $d unknown:ident; $d($d rest:tt)*) => {
                compile_error!("unknown named config default");
            };
        }
        // One recursive walker hop per ordinary field avoids increasing the
        // crate's recursion limit. These are policy data, not model branches.
        config_schema! { @walker $d $e [$derive $v $s $f] [$($entries)*] [$($fields)*] {
            required(Text) => [::std::string::String] [];
            required(U64) => [::core::primitive::u64] [];
            required(U32) => [::core::primitive::u32] [];
            required(Bool) => [::core::primitive::bool] [];
            required(Decimal) => [::std::string::String] [#[serde(deserialize_with = "decimal_string")]];
            required(Integral) => [::core::primitive::u64] [#[serde(deserialize_with = "integral_u64")]];
            default(Bool) => [::core::primitive::bool] [#[serde(default)]];
            default(F64) => [::core::primitive::f64] [#[serde(default)]];
            optional(U32, implicit, keep) => [::std::option::Option<::core::primitive::u32>] [];
            optional(U32, implicit, skip_none) => [::std::option::Option<::core::primitive::u32>] [#[serde(skip_serializing_if = "Option::is_none")]];
            optional(U32, explicit, keep) => [::std::option::Option<::core::primitive::u32>] [#[serde(default)]];
            optional(U32, explicit, skip_none) => [::std::option::Option<::core::primitive::u32>] [#[serde(default, skip_serializing_if = "Option::is_none")]];
            optional(U64, implicit, keep) => [::std::option::Option<::core::primitive::u64>] [];
            optional(U64, implicit, skip_none) => [::std::option::Option<::core::primitive::u64>] [#[serde(skip_serializing_if = "Option::is_none")]];
            optional(U64, explicit, keep) => [::std::option::Option<::core::primitive::u64>] [#[serde(default)]];
            optional(U64, explicit, skip_none) => [::std::option::Option<::core::primitive::u64>] [#[serde(default, skip_serializing_if = "Option::is_none")]];
            optional(Bool, implicit, keep) => [::std::option::Option<::core::primitive::bool>] [];
            optional(Bool, implicit, skip_none) => [::std::option::Option<::core::primitive::bool>] [#[serde(skip_serializing_if = "Option::is_none")]];
            optional(Bool, explicit, keep) => [::std::option::Option<::core::primitive::bool>] [#[serde(default)]];
            optional(Bool, explicit, skip_none) => [::std::option::Option<::core::primitive::bool>] [#[serde(default, skip_serializing_if = "Option::is_none")]];
            optional(Json, implicit, keep) => [::std::option::Option<::serde_json::Value>] [];
            optional(Json, implicit, skip_none) => [::std::option::Option<::serde_json::Value>] [#[serde(skip_serializing_if = "Option::is_none")]];
            optional(Json, explicit, keep) => [::std::option::Option<::serde_json::Value>] [#[serde(default)]];
            optional(Json, explicit, skip_none) => [::std::option::Option<::serde_json::Value>] [#[serde(default, skip_serializing_if = "Option::is_none")]];
            optional(StringList, implicit, keep) => [::std::option::Option<::std::vec::Vec<::std::string::String>>] [];
            optional(StringList, implicit, skip_none) => [::std::option::Option<::std::vec::Vec<::std::string::String>>] [#[serde(skip_serializing_if = "Option::is_none")]];
            optional(StringList, explicit, keep) => [::std::option::Option<::std::vec::Vec<::std::string::String>>] [#[serde(default)]];
            optional(StringList, explicit, skip_none) => [::std::option::Option<::std::vec::Vec<::std::string::String>>] [#[serde(default, skip_serializing_if = "Option::is_none")]];
        } }
    };
    (@walker $d:tt $e:ident [$derive:ident $v:vis $s:ident $f:ident]
        [$($entries:tt)*] [$($fields:tt)*]
        { $($policy:ident ($($args:tt)*) => [$ty:ty] [$($attrs:tt)*];)* }
    ) => {
        macro_rules! $f {
            ($d dollar:tt; [$d($d out:tt)*] [$d($d ids:ident)*] [$d($d census:tt)*] []) => {
                config_schema! { @done $d dollar $e [$derive $v $s $f]
                    [$($entries)*] [$d($d out)*] [$d($d ids)*] [$d($d census)*] }
            };
            $(
                ($d dollar:tt; [$d($d out:tt)*] [$d($d ids:ident)*] [$d($d census:tt)*] [
                    $d fv:vis $d name:ident : $policy($($args)*); $d($d todo:tt)*
                ]) => {
                    $f! { $d dollar;
                        [$d($d out)* $($attrs)* $d fv $d name: $ty,]
                        [$d($d ids)* $d name]
                        [$d($d census)* [ordinary $d name $policy($($args)*)]]
                        [$d($d todo)*] }
                };
            )*
            ($d dollar:tt; [$d($d out:tt)*] [$d($d ids:ident)*] [$d($d census:tt)*] [
                $d fv:vis $d name:ident : named($d key:ident); $d($d todo:tt)*
            ]) => {
                $s! { @lookup $d key; [$d dollar $f
                    [$d($d out)*] [$d($d ids)*] [$d($d census)*]
                    [$d($d todo)*] [$d fv $d name]] }
            };
            ($d($d rest:tt)*) => {
                compile_error!("unsupported config field policy");
            };
        }
        $f! { $d; [] [] [] [$($fields)*] }
    };
    (@default_kind Text) => {};
    (@default_kind Decimal) => {};
    (@default_kind Integral) => {};
    (@named Text $default:ident $path:literal ($borrowed:expr) $cx:tt) => {
        config_schema! { @field $cx [::std::string::String] [#[serde(default = $path)]]
            Text ($borrowed) }
    };
    (@named Decimal $default:ident $path:literal ($borrowed:expr) $cx:tt) => {
        config_schema! { @field $cx [::std::string::String]
            [#[serde(default = $path, deserialize_with = "decimal_string")]] Decimal ($borrowed) }
    };
    (@named Integral $default:ident $path:literal ($borrowed:expr) $cx:tt) => {
        config_schema! { @field $cx [::core::primitive::u64]
            [#[serde(default = $path, deserialize_with = "integral_u64")]] Integral ($borrowed) }
    };
    (@field [$d:tt $f:ident [$($out:tt)*] [$($ids:ident)*]
        [$($census:tt)*]
        $todo:tt [$v:vis $name:ident]] [$ty:ty] [$($attrs:tt)*] $kind:ident ($borrowed:expr)
    ) => {
        $f! { $d; [$($out)* $($attrs)* $v $name: $ty,] [$($ids)* $name]
            [$($census)* [named $name $kind ($borrowed)]]
            $todo }
    };
    (@done $d:tt $e:ident [eq_config $v:vis $s:ident $f:ident] $entries:tt $out:tt $ids:tt $census:tt) => {
        config_schema! { @emit $d $e [$v $s $f] $entries $out $ids $census
            [Clone, Debug, Deserialize, Eq, PartialEq, Serialize] }
    };
    (@done $d:tt $e:ident [config $v:vis $s:ident $f:ident] $entries:tt $out:tt $ids:tt $census:tt) => {
        config_schema! { @emit $d $e [$v $s $f] $entries $out $ids $census
            [Clone, Debug, Deserialize, Serialize] }
    };
    (@emit $d:tt $e:ident [$v:vis $s:ident $f:ident] [$($entries:tt)*]
        [$($out:tt)*] [$($ids:ident)*] [$($census:tt)*] [$($derive:ident),*]
    ) => {
        macro_rules! $e {
            (consumed $d view:ident) => {
                config_schema! { @consumed $d view $s [$($census)*] }
            };
            () => {
                #[derive($($derive),*)]
                $v struct $s { $($out)* }
                config_schema! { @census_impl $s [$($census)*] }
                #[derive(Clone, Copy, Debug, Eq, PartialEq)]
                #[allow(non_camel_case_types)]
                enum $f { $($ids,)* }
                impl $f {
                    fn as_str(self) -> &'static ::core::primitive::str {
                        match self { $(Self::$ids => stringify!($ids),)* }
                    }
                }
            };
        }
        config_schema! { @next $d; $($entries)* }
    };
    // Opt-in test emitter. The original emitter and its serde contract above
    // remain independent. Only consumed scalar policies have implementations.
    (@consumed $view:ident $owned:ident $policies:tt) => {
        config_schema! { @consumed_fields $view $owned [document 'a this] [] [] [] $policies }
    };
    (@consumed_fields $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        [$($fields:tt)*] [$($read:tt)*] [$($name:ident $kind:ident)*] []) => {
        #[cfg(test)]
        #[derive(Debug, serde::Serialize)]
        struct $view<$lt> { $($fields)* }
        #[cfg(test)]
        impl<$lt> $view<$lt> {
            fn borrow($doc: &$lt serde_json::Value) -> Result<Self, crate::config_census::CensusError> {
                if !$doc.is_object() { return Err(crate::config_census::CensusError::InvalidField); }
                Ok(Self { $($read)* })
            }
            fn materialize(&self) -> Result<$owned, MaterializeError> {
                let $this = self;
                // Stack-only plan follows declaration order. Validate every
                // layout and the total before acquiring any new backing.
                let lengths = [$(config_schema! { @consumed_len $kind $this.$name }?,)*];
                checked_materialization_total(&lengths)?;
                let mut lengths = lengths.into_iter();
                Ok($owned { $($name: config_schema! { @consumed_owned $kind
                    $this.$name, lengths.next().ok_or(MaterializeError::Length)? },)* })
            }
        }
    };
    (@consumed_fields $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        $fields:tt $read:tt $own:tt
        [[ordinary $name:ident required($kind:ident)] $($todo:tt)*]) => {
        config_schema! { @consumed_add $view $owned [$doc $lt $this] $fields $read $own
            [$($todo)*] $name $kind []
            (config_schema! { @consumed_value $kind crate::config_census::required($doc, stringify!($name))? }) }
    };
    (@consumed_fields $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        $fields:tt $read:tt $own:tt
        [[named $name:ident $kind:ident ($default:expr)] $($todo:tt)*]) => {
        config_schema! { @consumed_add $view $owned [$doc $lt $this] $fields $read $own
            [$($todo)*] $name $kind []
            (match $doc.get(stringify!($name)) {
                Some(value) => config_schema! { @consumed_value $kind value },
                None => config_schema! { @consumed_default $kind $default },
            }) }
    };
    (@consumed_fields $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        $fields:tt $read:tt $own:tt
        [[ordinary $name:ident optional($kind:ident, $presence:ident, skip_none)] $($todo:tt)*]) => {
        config_schema! { @consumed_kind $kind $lt [optional $view $owned [$doc $lt $this]
            $fields $read $own [$($todo)*] $name $kind
            [#[serde(skip_serializing_if = "Option::is_none")]]] }
    };
    (@consumed_fields $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        $fields:tt $read:tt $own:tt
        [[ordinary $name:ident optional($kind:ident, $presence:ident, keep)] $($todo:tt)*]) => {
        config_schema! { @consumed_kind $kind $lt [optional $view $owned [$doc $lt $this]
            $fields $read $own [$($todo)*] $name $kind []] }
    };
    (@consumed_typed [optional $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        [$($fields:tt)*] [$($read:tt)*] [$($own:tt)*] [$($todo:tt)*]
        $name:ident $kind:ident [$($attrs:tt)*]] $ty:ty) => {
        config_schema! { @consumed_fields $view $owned [$doc $lt $this]
            [$($fields)* $($attrs)* $name: Option<$ty>,]
            [$($read)* $name: match $doc.get(stringify!($name)) {
                None | Some(serde_json::Value::Null) => None,
                Some(value) => Some(config_schema! { @consumed_value $kind value }),
            },]
            [$($own)* $name Scalar] [$($todo)*] }
    };
    (@consumed_add $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        $fields:tt $read:tt $own:tt $todo:tt
        $name:ident $kind:ident $attrs:tt ($value:expr)) => {
        config_schema! { @consumed_kind $kind $lt [required $view $owned [$doc $lt $this]
            $fields $read $own $todo $name $kind $attrs ($value)] }
    };
    (@consumed_typed [required $view:ident $owned:ident [$doc:ident $lt:lifetime $this:ident]
        [$($fields:tt)*] [$($read:tt)*] [$($own:tt)*] $todo:tt
        $name:ident $kind:ident [$($attrs:tt)*] ($value:expr)] $ty:ty) => {
        config_schema! { @consumed_fields $view $owned [$doc $lt $this]
            [$($fields)* $($attrs)* $name: $ty,]
            [$($read)* $name: $value,]
            [$($own)* $name $kind] $todo }
    };
    (@consumed_kind Text $lt:lifetime $cx:tt) => { config_schema! { @consumed_typed $cx &$lt str } };
    (@consumed_kind Decimal $lt:lifetime $cx:tt) => { config_schema! { @consumed_typed $cx Decimal<$lt> } };
    (@consumed_kind Integral $lt:lifetime $cx:tt) => { config_schema! { @consumed_typed $cx u64 } };
    (@consumed_kind U64 $lt:lifetime $cx:tt) => { config_schema! { @consumed_typed $cx u64 } };
    (@consumed_kind U32 $lt:lifetime $cx:tt) => { config_schema! { @consumed_typed $cx u32 } };
    (@consumed_kind Bool $lt:lifetime $cx:tt) => { config_schema! { @consumed_typed $cx bool } };
    (@consumed_value Text $value:expr) => {
        ($value).as_str().ok_or(crate::config_census::CensusError::InvalidField)?
    };
    (@consumed_value Decimal $value:expr) => { Decimal::borrow($value)? };
    (@consumed_value Integral $value:expr) => {
        ($value).as_number().and_then(crate::borrowed_integral_number)
            .ok_or(crate::config_census::CensusError::InvalidField)?
    };
    (@consumed_value U64 $value:expr) => { crate::config_census::scalar_u64($value)? };
    (@consumed_value U32 $value:expr) => { crate::config_census::scalar_u32($value)? };
    (@consumed_value Bool $value:expr) => { crate::config_census::scalar_bool($value)? };
    (@consumed_default Text $value:expr) => { $value };
    (@consumed_default Decimal $value:expr) => { Decimal::Text($value) };
    (@consumed_default Integral $value:expr) => { $value };
    (@consumed_len Text $value:expr) => { Ok::<usize, MaterializeError>(($value).len()) };
    (@consumed_len Decimal $value:expr) => { ($value).payload_len() };
    (@consumed_len $kind:ident $value:expr) => { Ok::<usize, MaterializeError>(0) };
    (@consumed_owned Text $value:expr, $len:expr) => { exact_text($value, $len)? };
    (@consumed_owned Decimal $value:expr, $len:expr) => { ($value).materialize($len)? };
    (@consumed_owned $kind:ident $value:expr, $len:expr) => { { let _ = $len; $value } };
    // The walker retains only ordered tagged policies, never local identifier
    // references. Introduce bindings after the zero-argument emitter expands,
    // then forward the same captured identifiers to declarations and all uses.
    (@census_impl $s:ident $policies:tt) => {
        config_schema! { @census_impl $s [document census] $policies }
    };
    (@census_impl $s:ident [$doc:ident $acc:ident] [$($policy:tt)*]) => {
        impl $s {
            #[allow(dead_code)]
            pub(crate) fn serialized_source_census($doc: &::serde_json::Value)
                -> ::core::result::Result<::core::option::Option<crate::config_census::TypedSerializedCensus>,
                    crate::config_census::CensusError> {
                let mut $acc = crate::config_census::Accumulator::new($doc)?;
                $(config_schema! { @census_dispatch $acc $doc $policy };)*
                $acc.finish()
            }
        }
    };
    (@census_dispatch $acc:ident $doc:ident [ordinary $name:ident $policy:ident($($args:tt)*)]) => {
        config_schema! { @census $acc $doc $name $policy($($args)*) }
    };
    (@census_dispatch $acc:ident $doc:ident [named $name:ident $kind:ident ($borrowed:expr)]) => {
        config_schema! { @census_named $acc $doc $name $kind ($borrowed) }
    };
    (@census $acc:ident $doc:ident $name:ident required($kind:ident)) => {
        config_schema! { @value $acc stringify!($name), $kind,
            crate::config_census::required($doc, stringify!($name))? }
    };
    (@census $acc:ident $doc:ident $name:ident default(Bool)) => {
        match $doc.get(stringify!($name)) {
            Some(value) => config_schema! { @value $acc stringify!($name), Bool, value },
            None => $acc.boolean(stringify!($name), false)?,
        }
    };
    (@census $acc:ident $doc:ident $name:ident default(F64)) => {
        match $doc.get(stringify!($name)) {
            Some(value) => $acc.f64(stringify!($name), crate::config_census::scalar_f64(value)?)?,
            None => $acc.f64(stringify!($name), 0.0)?,
        }
    };
    (@census $acc:ident $doc:ident $name:ident optional($kind:ident, $presence:ident, $none:ident)) => {
        match $doc.get(stringify!($name)) {
            None | Some(::serde_json::Value::Null) => config_schema! { @none $acc stringify!($name), $none },
            Some(value) => config_schema! { @value $acc stringify!($name), $kind, value },
        }
    };
    (@census_named $acc:ident $doc:ident $name:ident $kind:ident ($borrowed:expr)) => {
        match $doc.get(stringify!($name)) {
            Some(value) => config_schema! { @value $acc stringify!($name), $kind, value },
            None => config_schema! { @default_value $acc stringify!($name), $kind, $borrowed },
        }
    };
    (@none $acc:ident $key:expr, keep) => { $acc.null($key)? };
    (@none $acc:ident $key:expr, skip_none) => { () };
    (@default_value $acc:ident $key:expr, Text, $value:expr) => { $acc.text($key, $value)? };
    (@default_value $acc:ident $key:expr, Decimal, $value:expr) => { $acc.text($key, $value)? };
    (@default_value $acc:ident $key:expr, Integral, $value:expr) => { $acc.u64($key, $value)? };
    (@value $acc:ident $key:expr, Text, $value:expr) => {
        $acc.text($key, ($value).as_str().ok_or(crate::config_census::CensusError::InvalidField)?)?
    };
    (@value $acc:ident $key:expr, Decimal, $value:expr) => { $acc.decimal($key, $value)? };
    (@value $acc:ident $key:expr, Integral, $value:expr) => {
        $acc.u64($key, ($value).as_number().and_then(crate::borrowed_integral_number)
            .ok_or(crate::config_census::CensusError::InvalidField)?)?
    };
    (@value $acc:ident $key:expr, U64, $value:expr) => { $acc.u64($key, crate::config_census::scalar_u64($value)?)? };
    (@value $acc:ident $key:expr, U32, $value:expr) => { $acc.u32($key, crate::config_census::scalar_u32($value)?)? };
    (@value $acc:ident $key:expr, Bool, $value:expr) => { $acc.boolean($key, crate::config_census::scalar_bool($value)?)? };
    (@value $acc:ident $key:expr, Json, $value:expr) => { $acc.json($key, $value)? };
    (@value $acc:ident $key:expr, StringList, $value:expr) => { $acc.string_list($key, $value)? };
    ($($unsupported:tt)*) => {
        compile_error!("unsupported config schema declaration or policy");
    };
}
