//! Ordinary constructor PUMA error-owner cut, not a whole-constructor quote.
//!
//! Each mapped failure immediately propagates with `?`: no later edge runs and
//! no earlier mapped String remains. The build closure returns Error; its
//! temporary String failures are consumed by allocation before collect returns
//! to the outer mapper. Those earlier owners need separate bounds, not another
//! simultaneous PUMA String. The disk overflow literal is lazy and is never
//! evaluated when payload() fails. Census's eager borrowed literals stay as-is.
//!
//! The mapper requests one literal copy, at most 36 bytes. This is requested
//! backing only: not String capacity, allocator footprint/work, formatter work,
//! cleanup work, or a bound on how long the caller retains the returned String.
//! Public-file wrappers remain unchanged. Their fixed layout constants are Ok
//! on the qualified test target below; this does not generalize to other ABIs.

use super::*;

fn tokens(text: &str) -> String {
    text.lines().map(|line| line.split("//").next().unwrap()).collect::<String>()
        .chars().filter(|c| !c.is_whitespace()).collect()
}

#[test]
fn ordinary_constructor_actual_mapper_bindings_and_serial_failure_exits() {
    let source = include_str!("compact_publisher.rs");
    assert!(source.contains("use super::compact_publisher_scan::{compact_norm_error, Scan};"));
    let body = source.split_once("fn construct(").unwrap().1
        .split_once("pub(super) fn retained(").unwrap().0;
    // Pin all three direct edges, in order, and BOTH macro bindings. These are
    // the real function item operands, not a parallel modeled error path.
    assert_eq!(body.matches(".map_err(compact_norm_error)?").count(), 3);
    assert!(!body.contains("map_err(native)"));
    // tokens() removes spaces inside literals too. Independently pin exact raw
    // bytes at this constructor edge, then check its structural order below.
    let disk_tail = r#"compact_disk_tail!(owner,disk_bytes,compact_norm_error,String::from("compact publisher capacity overflow"));"#;
    assert_eq!(body.matches(disk_tail).count(), 1);
    let body = tokens(body);
    let mut cursor = 0;
    for site in [
        r#"letbegin=ifpending{SourceHeaderEntry::prepare_compact}else{SourceHeaderEntry::begin};"#,
        r#"letmutheader=begin(experiment,config,rows,outputs,session,source,composition,).map_err(compact_norm_error)?;"#,
        r#"compact_constructor_census!(header,rows,outputs,Self,add,mul,compact_norm_error,"#,
        r#"letroot=header.clone_collection_budget().map_err(compact_norm_error)?;"#,
        r#"
            #[cfg(test)]
            tests::structural_puma_seam::before_manifest_reservation_collect(&header, manifest_bytes);
            #[cfg(test)]
            let (constructor_manifest_bytes, constructor_initial_collection_bytes) =
                dense_constructor_operand_tests::operands(
                    &header, records, width, norm_bytes, manifest_bytes, collection_bytes,
                    initial_collection_bytes, visits, initial_visits, (count, max_id_bytes))?;
            let owner = header.collect({
                #[cfg(test)]
                { tests::structural_puma_seam::manifest_reservation_operand(constructor_manifest_bytes) }
                #[cfg(not(test))]
                { manifest_bytes }
            }, {
                #[cfg(test)]
                { constructor_initial_collection_bytes }
                #[cfg(not(test))]
                { initial_collection_bytes }
            }, initial_visits, |original, _| {
                #[cfg(test)]
                dense_constructor_operand_tests::before_body();
                compact_build_body!(original,directory,root,norm_scan,norm_bytes,names)
            })
                .map_err(compact_norm_error)?;
        "#,
        disk_tail,
        r#"Ok(Self{"#,
    ] {
        let site = tokens(site);
        cursor += body[cursor..].find(&site).expect(&site) + site.len();
    }
    let census = tokens(source.split_once("macro_rules! compact_constructor_census {").unwrap().1
        .split_once("macro_rules! compact_disk_tail {").unwrap().0);
    assert_eq!(census.matches(".map_err($map)?").count(), 9);
    let tail = tokens(source.split_once("macro_rules! compact_disk_tail {").unwrap().1
        .split_once("// Borrow only shapes;").unwrap().0);
    assert_eq!(tail, tokens(r#"
        ($owner:ident,$disk_bytes:ident,$map:ident,$overflow:expr) => {
            let $disk_bytes = checked_disk_demand(&$owner.payload().map_err($map)?.shapes)
                .ok_or_else(|| $overflow)?;
        };
    }
    "#));
    let build = tokens(source.split_once("macro_rules! compact_build_body {").unwrap().1
        .split_once("fn seeded_build_factory(").unwrap().0);
    assert!(build.contains("program::source_shapes_from_plan($original.plan(),WeightMode::Public).map_err(allocation)?;"));
    assert!(tokens(source).contains("fnallocation(_:implstd::fmt::Display)->Error{Error::Bounds}"));
    // Shared formatter and the unrelated raw-host / fixture routes stay native.
    assert!(tokens(source).contains("fnnative(e:Error)->String{e.to_string()}"));
    assert!(source.contains("RawHost::prepare(header).map_err(native)"));
    assert!(source.contains("compact_constructor_census!(header,rows,outputs,CompactPublisher,add,mul,native,"));
}

#[test]
fn mapper_literal_copy_requested_backing_and_existing_display_parity() {
    // Existing scan_quote test checks every exact Display byte. Here bind the
    // sibling import and independently bound the same actual function's request.
    let map: fn(pllm_core::puma::Error) -> String = compact_norm_error;
    let mut largest = 0;
    for error in [Error::Bounds, Error::Allocation, Error::Binding, Error::Role,
        Error::Phase, Error::Shape, Error::Entropy, Error::Retired] {
        let text = map(error);
        assert_eq!(text, error.to_string()); // comparison only, never production
        assert!(text.len() <= 36);
        largest = largest.max(text.len());
    }
    assert_eq!(largest, 36);
    let source = include_str!("compact_publisher_scan.rs");
    let mapper = source.split_once("pub(super) fn compact_norm_error(").unwrap().1
        .split_once("fn compact_write_error_typed(").unwrap().0;
    assert_eq!(mapper.matches("String::from(message)").count(), 1);
    assert_eq!(mapper.matches("Error::").count(), 8);
    assert!(!mapper.contains("format!"));
    assert!(!mapper.contains("to_string"));
}

#[cfg(all(target_os = "macos", target_pointer_width = "64"))]
#[test]
fn qualified_layout_wrappers_have_no_error_string_owner() {
    use pllm_core::public_file;
    let backing = public_file::BACKING_BYTES.expect("qualified backing layout");
    let writer = public_file::WRITER_CREATION_BYTES.expect("qualified writer layout");
    assert_eq!(public_file::backing_bytes(), Ok(backing));
    assert_eq!(public_file::writer_creation_bytes(), Ok(writer));
    // Keep calls at their original census operands; no substituted wrapper or
    // claimed error bound for arbitrary layout/formatter implementations.
    let source = include_str!("compact_publisher.rs");
    let body = tokens(source.split_once("fn construct(").unwrap().1
        .split_once("pub(super) fn retained(").unwrap().0);
    assert!(body.contains("[],[],pllm_core::public_file::backing_bytes()?,pllm_core::public_file::writer_creation_bytes()?);"));
}
